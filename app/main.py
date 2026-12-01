import logging
import os
import tempfile
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from faster_whisper import WhisperModel, decode_audio

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "25")) * 1024 * 1024
CHUNK_SIZE = 1024 * 1024
ALLOWED_EXTENSIONS = {".wav", ".mp3"}

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

logger = logging.getLogger(__name__)
app = FastAPI(title="Speech Transcription Pipeline")

_model = None
_model_lock = threading.Lock()


def get_model() -> WhisperModel:
    global _model
    with _model_lock:
        if _model is None:
            _model = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE)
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
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
                )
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


def transcribe_file(path: Path) -> dict:
    try:
        audio = decode_audio(str(path))
    except Exception:
        raise HTTPException(status_code=422, detail="Audio could not be decoded. The file may be corrupt.")
    if audio.size == 0:
        raise HTTPException(status_code=422, detail="Audio contains no samples.")

    try:
        model = get_model()
        segments, info = model.transcribe(audio)
        # segments is a lazy generator; consuming it is what runs the transcription.
        segments = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in segments]
    except Exception:
        logger.exception("Transcription failed")
        raise HTTPException(status_code=500, detail="Transcription failed.")

    return {
        "language": info.language,
        "language_probability": round(info.language_probability, 3),
        "duration": round(info.duration, 2),
        "text": " ".join(s["text"] for s in segments if s["text"]),
        "segments": segments,
    }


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
async def transcribe(file: UploadFile):
    tmp_path, _ = await store_validated_upload(file)
    try:
        return await run_in_threadpool(transcribe_file, tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)
