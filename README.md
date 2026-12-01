# Speech Transcription Pipeline

FastAPI service that transcribes WAV and MP3 audio with [faster-whisper](https://github.com/SYSTRAN/faster-whisper).

## Setup

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --reload
```

The Whisper model is downloaded from Hugging Face on first use and loaded once per process, so the first request is slower.

## Configuration

| Variable | Default | Notes |
| --- | --- | --- |
| `WHISPER_MODEL` | `base` | Any faster-whisper model size, e.g. `tiny` for quick testing |
| `WHISPER_DEVICE` | `cpu` | |
| `WHISPER_COMPUTE_TYPE` | `int8` | |
| `MAX_UPLOAD_MB` | `25` | Maximum upload size |

## Endpoints

### `POST /transcribe`

Upload a `.wav` or `.mp3` file as multipart field `file`. The spoken language is detected automatically.

```bash
curl -X POST localhost:8000/transcribe -F "file=@sample.wav"
```

```json
{
  "language": "en",
  "language_probability": 0.996,
  "duration": 4.95,
  "text": "The quick brown fox jumps over the lazy dog. Speech recognition is working correctly.",
  "segments": [
    {"start": 0.0, "end": 3.0, "text": "The quick brown fox jumps over the lazy dog."},
    {"start": 3.0, "end": 5.0, "text": "Speech recognition is working correctly."}
  ]
}
```

Errors: `400` empty file, `413` file too large, `415` unsupported or mismatched format, `422` audio that cannot be decoded, `500` model failure.

### `POST /upload`

Validates an upload without transcribing it and returns `filename`, `format` and `size_bytes`.

## Tests

```bash
.venv/bin/python -m pytest
```

Transcription tests mock the model, so they do not download or run Whisper.
