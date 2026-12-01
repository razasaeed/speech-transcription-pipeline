import asyncio
import logging
import os
import tempfile
import threading
from pathlib import Path

import av
import numpy as np
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from faster_whisper import WhisperModel
from faster_whisper.vad import get_vad_model

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "200")) * 1024 * 1024
MAX_AUDIO_SECONDS = int(os.getenv("MAX_AUDIO_MINUTES", "60")) * 60
CHUNK_SECONDS = int(os.getenv("AUDIO_CHUNK_SECONDS", "300"))
MAX_CONCURRENT_TRANSCRIPTIONS = int(os.getenv("MAX_CONCURRENT_TRANSCRIPTIONS", "1"))
QUEUE_TIMEOUT_SECONDS = int(os.getenv("QUEUE_TIMEOUT_SECONDS", "300"))
CHUNK_SIZE = 1024 * 1024
MULTIPART_OVERHEAD_BYTES = 64 * 1024
ALLOWED_EXTENSIONS = {".wav", ".mp3"}
SAMPLE_RATE = 16000
CUT_SEARCH_SECONDS = 5

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
WHISPER_VAD = os.getenv("WHISPER_VAD", "true").lower() == "true"

logger = logging.getLogger(__name__)
app = FastAPI(title="Speech Transcription Pipeline")

_model = None
_model_lock = threading.Lock()
# CPU inference is compute-bound, so extra requests wait here instead of competing for cores and memory.
_transcription_slots = asyncio.Semaphore(MAX_CONCURRENT_TRANSCRIPTIONS)


def get_model() -> WhisperModel:
    global _model
    with _model_lock:
        if _model is None:
            _model = WhisperModel(
                WHISPER_MODEL,
                device=WHISPER_DEVICE,
                compute_type=WHISPER_COMPUTE_TYPE,
                num_workers=MAX_CONCURRENT_TRANSCRIPTIONS,
            )
        return _model


def detect_format(header: bytes) -> str | None:
    if header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return ".wav"
    # MP3 files start with an ID3 tag or an MPEG frame sync (11 set bits).
    if header[:3] == b"ID3" or (len(header) >= 2 and header[0] == 0xFF and header[1] & 0xE0 == 0xE0):
        return ".mp3"
    return None


async def save_upload(file: UploadFile, dest: Path) -> int:
    size = 0
    with dest.open("wb") as out:
        while chunk := await file.read(CHUNK_SIZE):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise upload_too_large_error()
            out.write(chunk)
    return size


async def store_validated_upload(file: UploadFile) -> tuple[Path, int]:
    """Validate the upload and write it to a temp file. The caller must delete the returned path."""
    extension = Path(file.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Only WAV and MP3 files are supported.")

    header = await file.read(12)
    if not header:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if detect_format(header) != extension:
        raise HTTPException(status_code=415, detail=f"File content is not a valid {extension[1:].upper()} file.")
    await file.seek(0)

    fd, tmp_name = tempfile.mkstemp(suffix=extension)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        return tmp_path, await save_upload(file, tmp_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def upload_too_large_error() -> HTTPException:
    return HTTPException(status_code=413, detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")


def too_long_error() -> HTTPException:
    return HTTPException(
        status_code=413,
        detail=f"Audio is longer than the {MAX_AUDIO_SECONDS // 60} minute limit.",
    )


def decode_samples(path: Path):
    """Stream-decode audio as 16 kHz mono float32 arrays, one decoded frame at a time."""
    try:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        with av.open(str(path), metadata_errors="ignore") as container:
            for packet in container.demux(audio=0):
                try:
                    frames = packet.decode()
                except av.error.InvalidDataError:
                    continue
                for frame in frames:
                    for out in resampler.resample(frame):
                        yield out.to_ndarray().reshape(-1).astype(np.float32) / 32768.0
        for out in resampler.resample(None):
            yield out.to_ndarray().reshape(-1).astype(np.float32) / 32768.0
    except Exception:
        raise HTTPException(status_code=422, detail="Audio could not be decoded. The file may be corrupt.")


def check_duration(path: Path) -> None:
    """Count decoded samples, stopping at the limit.

    Container metadata is not trusted: a VBR MP3 without a Xing header can report several times its real
    duration. Decoding is hundreds of times faster than real time, so this pass is cheap next to transcription.
    """
    max_samples = MAX_AUDIO_SECONDS * SAMPLE_RATE
    total = 0
    for samples in decode_samples(path):
        total += len(samples)
        if total > max_samples:
            raise too_long_error()
    if total == 0:
        raise HTTPException(status_code=422, detail="Audio contains no samples.")


def quiet_cut_point(samples: np.ndarray) -> int:
    """Index in the middle of the longest non-speech stretch within the last few seconds.

    Uses the Silero VAD bundled with faster-whisper, which finds pauses far more reliably than signal energy
    when there is background noise.
    """
    window = 512  # Silero scores 32 ms windows
    search = samples[-CUT_SEARCH_SECONDS * SAMPLE_RATE:]
    search = search[len(search) % window:]
    speech_prob = get_vad_model()(search.copy()).reshape(-1)  # The model writes into its input array.
    quiet = speech_prob <= max(0.3, speech_prob.min())
    edges = np.flatnonzero(np.diff(np.concatenate([[0], quiet.astype(np.int8), [0]])))
    starts, ends = edges[::2], edges[1::2]
    longest = int(np.argmax(ends - starts))
    middle = (starts[longest] + ends[longest]) // 2
    return len(samples) - len(search) + middle * window


def iter_audio_chunks(path: Path):
    """Yield (offset_samples, samples) chunks of about CHUNK_SECONDS so memory stays bounded.

    Chunks are contiguous and cut at a quiet point, so no audio is dropped or repeated.
    """
    chunk_samples = CHUNK_SECONDS * SAMPLE_RATE
    pending, pending_len, offset = [], 0, 0
    for samples in decode_samples(path):
        pending.append(samples)
        pending_len += len(samples)
        if pending_len >= chunk_samples:
            buffer = np.concatenate(pending)
            cut = quiet_cut_point(buffer[:chunk_samples])
            yield offset, buffer[:cut]
            pending, pending_len, offset = [buffer[cut:]], len(buffer) - cut, offset + cut
    if pending_len:
        yield offset, np.concatenate(pending)


def transcribe_file(path: Path) -> dict:
    check_duration(path)

    try:
        model = get_model()
    except Exception:
        logger.exception("Model failed to load")
        raise HTTPException(status_code=500, detail="Transcription failed.")

    segments = []
    language = probability = None
    total_samples = 0
    for offset, samples in iter_audio_chunks(path):
        chunk_start = offset / SAMPLE_RATE
        chunk_end = (offset + len(samples)) / SAMPLE_RATE
        try:
            # Reusing the detected language keeps later chunks consistent. Word timestamps give accurate
            # segment boundaries; with VAD alone a segment after a pause starts where the previous one ended.
            chunk_segments, info = model.transcribe(
                samples, language=language, vad_filter=WHISPER_VAD, word_timestamps=True
            )
            chunk_segments = list(chunk_segments)  # Consuming the generator runs the inference.
        except Exception:
            logger.exception("Transcription failed")
            raise HTTPException(status_code=500, detail="Transcription failed.")

        # Without any speech the detected language is only a guess, so it is not reported.
        if language is None and chunk_segments:
            language, probability = info.language, info.language_probability
        total_samples = offset + len(samples)

        for s in chunk_segments:
            previous_end = segments[-1]["end"] if segments else 0.0
            start = min(max(chunk_start + s.start, previous_end), chunk_end)
            end = min(max(chunk_start + s.end, start), chunk_end)
            segments.append({"start": start, "end": end, "text": s.text.strip()})

    return {
        "language": language,
        "language_probability": round(probability, 3) if probability is not None else None,
        "duration": round(total_samples / SAMPLE_RATE, 2),
        "text": " ".join(s["text"] for s in segments if s["text"]),
        "segments": [{**s, "start": round(s["start"], 2), "end": round(s["end"], 2)} for s in segments],
    }


async def client_disconnected(request: Request) -> bool:
    # Request.is_disconnected() polls without yielding, so it misses a close uvicorn has not read yet.
    try:
        message = await asyncio.wait_for(request.receive(), timeout=0.1)
    except TimeoutError:
        return False
    return message["type"] == "http.disconnect"


@app.middleware("http")
async def reject_oversized_requests(request: Request, call_next):
    # The multipart body is spooled to disk before the endpoint runs, so reject declared oversizes up front.
    content_length = request.headers.get("content-length", "")
    if content_length.isdigit() and int(content_length) > MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD_BYTES:
        error = upload_too_large_error()
        return JSONResponse(status_code=error.status_code, content={"detail": error.detail})
    return await call_next(request)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
async def upload_audio(file: UploadFile):
    tmp_path, size = await store_validated_upload(file)
    try:
        return {"filename": file.filename, "format": tmp_path.suffix[1:], "size_bytes": size}
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/transcribe")
async def transcribe(request: Request, file: UploadFile):
    tmp_path, _ = await store_validated_upload(file)
    try:
        try:
            await asyncio.wait_for(_transcription_slots.acquire(), QUEUE_TIMEOUT_SECONDS)
        except TimeoutError:
            raise HTTPException(status_code=503, detail="Server is busy. Please retry later.")
        try:
            if await client_disconnected(request):
                logger.warning("Client disconnected while queued; skipping transcription")
                raise HTTPException(status_code=499, detail="Client disconnected.")
            return await run_in_threadpool(transcribe_file, tmp_path)
        finally:
            _transcription_slots.release()
    finally:
        tmp_path.unlink(missing_ok=True)
