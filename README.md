# Speech Transcription Pipeline

A FastAPI service that transcribes WAV and MP3 recordings into text with timestamped segments, using
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) (a CTranslate2 implementation of OpenAI Whisper).
The spoken language is detected automatically, and recordings up to 60 minutes are processed with bounded memory.

## Requirements

- Python 3.11 or newer
- Internet access on the first transcription, to download the Whisper model from Hugging Face (no account or token needed; `base` is about 150 MB and is cached afterwards)
- No system FFmpeg: audio is decoded with PyAV, which bundles FFmpeg

## Setup and running

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app
```

The API listens on `http://127.0.0.1:8000` (use `--port 8001` if that port is taken); interactive docs are at `/docs`. The model is loaded once per process on the first transcription request, so that request is slower.

## Transcribing a recording

Send the file as the multipart field `file`:

```bash
curl -X POST http://127.0.0.1:8000/transcribe -F "file=@recording.wav"
curl -X POST http://127.0.0.1:8000/transcribe -F "file=@recording.mp3"
```

Any WAV or MP3 works. On macOS a test file can be made with `say -o recording.wav --data-format=LEI16@16000 "Hello world"`.

Example response (a 5-second MP3, `base` model):

```json
{
  "language": "en",
  "language_probability": 0.998,
  "duration": 4.95,
  "text": "The quick brown fox jumps over the lazy dog. Speech recognition is working correctly.",
  "segments": [
    {"start": 0.0, "end": 2.32, "text": "The quick brown fox jumps over the lazy dog."},
    {"start": 2.92, "end": 4.64, "text": "Speech recognition is working correctly."}
  ]
}
```

Times are in seconds from the start of the recording. `language` and `language_probability` are `null` when no speech is found.

| Status | Meaning |
| --- | --- |
| `400` | Empty file or malformed request |
| `413` | File larger than `MAX_UPLOAD_MB`, or audio longer than `MAX_AUDIO_MINUTES` |
| `415` | Not a `.wav`/`.mp3` file, or content that does not match the extension |
| `422` | Audio that cannot be decoded or contains no samples |
| `500` | Model failure (details are logged, not returned) |
| `503` | No transcription slot became free within `QUEUE_TIMEOUT_SECONDS` |

`POST /upload` runs the same validation without transcribing and returns `filename`, `format` and `size_bytes`. `GET /health` returns `{"status": "ok"}`.

## How audio formats are handled

1. **Validation.** The extension must be `.wav` or `.mp3`, and the first bytes must match it: `RIFF....WAVE` for WAV, an `ID3` tag or MPEG frame sync for MP3. Renamed or non-audio files are rejected with `415` before anything is decoded.
2. **Storage.** The upload is streamed to a temporary file in 1 MB pieces and the size limit is enforced while writing. The file is deleted when the request ends, whether it succeeded or failed.
3. **Decoding.** PyAV decodes either format, at any sample rate or channel count, into the 16 kHz mono float audio Whisper expects. Decoding is streamed frame by frame, so the whole recording is never held in memory as raw audio. Undecodable packets in an otherwise valid file are skipped; files that cannot be opened return `422`.

## How long recordings are handled

1. **Duration check.** The audio is decoded once to count samples, stopping as soon as `MAX_AUDIO_MINUTES` is exceeded. Container metadata is not used because it can be wrong: a VBR MP3 without a Xing header reported 912 s for 132 s of audio in testing. Decoding ran at roughly 580× (MP3) to 1,400× (WAV) real time, so this pass is cheap.
2. **Windows.** The audio is decoded again and processed in windows of about `AUDIO_CHUNK_SECONDS` (5 minutes). faster-whisper computes features for its entire input at once (measured at about 59 MB of allocations per minute of audio), so windowing keeps memory roughly constant instead of growing with the recording.
3. **Cut points.** Each window ends in the middle of the longest pause that the Silero VAD (bundled with faster-whisper) finds in the window's last 5 seconds. Windows are contiguous, so no audio is dropped or repeated.
4. **Transcription.** Inside each window faster-whisper's own long-form decoding and VAD filter are used. Word timestamps are enabled because, with VAD alone, a segment that follows a pause was given the previous segment's end time as its start.
5. **Timeline.** Segment times are offset by the window's position, so they refer to the original recording, and they are kept non-negative, ordered and within the audio. The language detected in the first window with speech is reused for the rest.

## Configuration

All settings are environment variables:

| Variable | Default | Notes |
| --- | --- | --- |
| `WHISPER_MODEL` | `base` | Any faster-whisper model, e.g. `tiny` for quick testing or `small` for better accuracy |
| `WHISPER_DEVICE` | `cpu` | |
| `WHISPER_COMPUTE_TYPE` | `int8` | |
| `WHISPER_VAD` | `true` | Skip non-speech with the Silero VAD |
| `MAX_UPLOAD_MB` | `200` | Maximum upload size |
| `MAX_AUDIO_MINUTES` | `60` | Maximum audio duration |
| `AUDIO_CHUNK_SECONDS` | `300` | Window size for long audio |
| `MAX_CONCURRENT_TRANSCRIPTIONS` | `1` | Transcriptions run at once; other requests wait |
| `QUEUE_TIMEOUT_SECONDS` | `300` | How long a request may wait for a slot before `503` |

Example: `WHISPER_MODEL=tiny uvicorn app.main:app`.

## Tests

```bash
python -m pytest
```

The tests use generated audio and a fake Whisper model, so they need no recordings, network access or model download. They cover upload validation, error handling, temp-file cleanup, windowing and timestamp offsets, duration limits, malformed files, queue timeouts and model caching.

## Engineering decisions

- **faster-whisper on CPU with int8**: runs on a laptop without a GPU; `base` balances speed and accuracy.
- **Reuse faster-whisper's long-form decoding and VAD**: the only custom layer is windowing, added because of the measured memory growth.
- **Synchronous request, worker thread**: inference runs in a thread pool so the event loop stays responsive (`/health` answered in 2–3 ms during transcription). Concurrency is limited with a semaphore because CPU inference is compute-bound; queued requests time out and are skipped if the client has disconnected.
- **Model loaded once per process**, lazily and behind a lock.

## Measured results

Measured on a 2019 Intel MacBook (16 GB RAM), `base` model, CPU, int8, with default settings. Speech was synthetic (macOS `say`) so word error rate (WER) could be computed against the script; numbers are written as digits by the model and were normalised before scoring.

| Recording | Processing time | WER | Peak server memory |
| --- | --- | --- | --- |
| 111.5 s WAV | 10.5 s | 1.1% | 463 MB |
| 111.5 s MP3 | 10.6 s | 1.1% | 450 MB |
| 20.4 min WAV | 121–175 s (varied between runs) | 0.8% | 747 MB |
| 20.4 min WAV in one window (no windowing, for comparison; measured before word timestamps were enabled) | 225 s | 0.8% | 1,625 MB |

On a 178.5 s recording with pauses of 1–45 s, run clean and with added background noise at 10 dB and 0 dB signal-to-noise ratio, WER was 1.1–1.5% with default settings, no text was produced during pauses, and paragraph start and end times were within 0.4 s of the true values. One user-provided Urdu recording (71.5 s) was detected as Urdu and transcribed in 19.8 s; without a reference transcript its accuracy was not measured, though it contained visible spelling errors.

## Known limitations

- Accuracy figures come from synthetic speech; noisy real-world audio, overlapping speakers and music were not evaluated. Non-English accuracy with `base` is noticeably lower; a larger model helps at the cost of speed.
- Transcription is synchronous: a 60-minute recording keeps the request open for several minutes. A job queue would be the next step for production use.
- A transcription that has started cannot be cancelled if the client disconnects (Python threads cannot be interrupted).
- If a window's last 5 seconds contain no pause, the cut can fall inside a word. With 5-minute windows this affects at most one word per cut.
- Requests that declare an oversized `Content-Length` are rejected before upload, but chunked uploads are stored before the size limit applies; a reverse-proxy body limit is recommended in deployment.
- The queue is bounded by time, not length, and there is no authentication or rate limiting.
- One language is assumed per recording.
