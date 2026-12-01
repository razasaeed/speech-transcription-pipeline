import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "25")) * 1024 * 1024
CHUNK_SIZE = 1024 * 1024
ALLOWED_EXTENSIONS = {".wav", ".mp3"}

app = FastAPI(title="Speech Transcription Pipeline")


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


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
async def upload_audio(file: UploadFile):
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
        size = await save_upload(file, tmp_path)
        # Transcription will use tmp_path here in a later phase.
        return {"filename": file.filename, "format": extension[1:], "size_bytes": size}
    finally:
        tmp_path.unlink(missing_ok=True)
