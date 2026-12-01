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
| `WHISPER_VAD` | `true` | Skip silence with faster-whisper's Silero VAD |
| `MAX_UPLOAD_MB` | `200` | Maximum upload size |
| `MAX_AUDIO_MINUTES` | `60` | Maximum audio duration |
| `AUDIO_CHUNK_SECONDS` | `300` | Size of the windows long audio is processed in |
| `MAX_CONCURRENT_TRANSCRIPTIONS` | `1` | Further requests wait for a free slot |
| `QUEUE_TIMEOUT_SECONDS` | `300` | How long a request may wait for a slot before `503` |

## Long recordings

Audio is decoded as a stream and transcribed in windows of about `AUDIO_CHUNK_SECONDS`, so memory stays roughly constant instead of growing with the recording length. Each window is cut in the middle of the longest pause the Silero VAD finds in its last few seconds, so words are not split even with background noise, and segment timestamps are offset back onto the original timeline. Within a window, faster-whisper's own long-form decoding and VAD are used, with word timestamps enabled so segment boundaries stay accurate around pauses. The language detected in the first window with speech is reused for the rest of the recording; audio without speech returns `null` for the language.

The duration limit is checked by decoding the audio rather than trusting container metadata, which is wrong for some VBR MP3 files.

Transcription runs in a worker thread, so the event loop stays responsive. Requests whose client disconnects while queued are skipped.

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

Errors: `400` empty file, `413` file too large or audio longer than the duration limit, `415` unsupported or mismatched format, `422` audio that cannot be decoded or has no samples, `500` model failure, `503` no transcription slot within `QUEUE_TIMEOUT_SECONDS`.

### `POST /upload`

Validates an upload without transcribing it and returns `filename`, `format` and `size_bytes`.

## Tests

```bash
.venv/bin/python -m pytest
```

Transcription tests mock the model, so they do not download or run Whisper.
