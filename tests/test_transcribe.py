import asyncio
import io
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main

client = TestClient(main.app)
RATE = main.SAMPLE_RATE


def speech_like(seconds: float) -> np.ndarray:
    """2 s tone bursts separated by 1 s of silence, as int16 samples."""
    t = np.arange(int(seconds * RATE))
    tone = (np.sin(2 * np.pi * 440 * t / RATE) * 10000).astype(np.int16)
    tone[(t // RATE) % 3 == 2] = 0
    return tone


def wav_bytes(samples: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(samples.tobytes())
    return buffer.getvalue()


def vbr_mp3_without_xing_header(samples: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp3", options={"write_xing": "0"}) as out:
        stream = out.add_stream("libmp3lame", rate=RATE, layout="mono")
        stream.codec_context.qscale = 4
        stream.codec_context.flags |= av.codec.context.Flags.qscale
        frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = RATE
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            out.mux(packet)
    return buffer.getvalue()


class FakeModel:
    """Returns two segments per chunk, with timestamps relative to the chunk like faster-whisper."""

    def __init__(self, error=None, segments=None):
        self.error = error
        self.segments = segments
        self.calls = []
        self.seen_temp_files = []

    def transcribe(self, audio, language=None, **options):
        self.calls.append({"samples": len(audio), "language": language})
        self.options = options
        self.seen_temp_files = list(Path(tempfile.gettempdir()).iterdir())
        if self.error:
            raise self.error
        length = len(audio) / RATE
        n = len(self.calls)
        segments = self.segments if self.segments is not None else [
            SimpleNamespace(start=0.0, end=length / 2, text=f" Part {n}a."),
            SimpleNamespace(start=length / 2, end=length, text=f" Part {n}b."),
        ]
        info = SimpleNamespace(language=language or "en", language_probability=0.9876)
        return iter(segments), info


@pytest.fixture
def tmp_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(main, "get_model", lambda: model)
    return model


def transcribe(content, name="speech.wav"):
    return client.post("/transcribe", files={"file": (name, content, "application/octet-stream")})


def test_returns_language_text_and_segments(fake_model, tmp_dir):
    response = transcribe(wav_bytes(speech_like(2.5)))
    assert response.status_code == 200
    assert response.json() == {
        "language": "en",
        "language_probability": 0.988,
        "duration": 2.5,
        "text": "Part 1a. Part 1b.",
        "segments": [
            {"start": 0.0, "end": 1.25, "text": "Part 1a."},
            {"start": 1.25, "end": 2.5, "text": "Part 1b."},
        ],
    }
    assert fake_model.calls == [{"samples": int(2.5 * RATE), "language": None}]
    assert fake_model.options == {"vad_filter": True, "word_timestamps": True}


def test_temp_file_exists_during_transcription_and_is_removed_after(fake_model, tmp_dir):
    transcribe(wav_bytes(speech_like(1)))
    assert len(fake_model.seen_temp_files) == 1
    assert list(tmp_dir.iterdir()) == []


def test_reuses_validation(fake_model):
    response = transcribe(b"hello", name="notes.txt")
    assert response.status_code == 415
    assert fake_model.calls == []


def test_corrupt_audio_returns_422(fake_model, tmp_dir):
    corrupt = b"RIFF\x24\x00\x00\x00WAVE" + bytes(range(256)) * 8
    response = transcribe(corrupt)
    assert response.status_code == 422
    assert "could not be decoded" in response.json()["detail"]
    assert fake_model.calls == []
    assert list(tmp_dir.iterdir()) == []


def test_audio_without_samples_returns_422(fake_model):
    response = transcribe(wav_bytes(np.zeros(0, dtype=np.int16)))
    assert response.status_code == 422
    assert response.json()["detail"] == "Audio contains no samples."


def test_model_failure_returns_500(fake_model, tmp_dir):
    fake_model.error = RuntimeError("inference crashed")
    response = transcribe(wav_bytes(speech_like(1)))
    assert response.status_code == 500
    assert response.json()["detail"] == "Transcription failed."
    assert list(tmp_dir.iterdir()) == []


def test_model_is_loaded_once(monkeypatch):
    loads = []

    def fake_whisper_model(*args, **kwargs):
        loads.append((args, kwargs))
        return FakeModel()

    monkeypatch.setattr(main, "_model", None)
    monkeypatch.setattr(main, "WhisperModel", fake_whisper_model)
    first = main.get_model()
    second = main.get_model()
    assert first is second
    assert loads == [(("base",), {"device": "cpu", "compute_type": "int8", "num_workers": 1})]


def energy_vad(audio):
    """Stand-in for Silero, which does not treat the synthetic tone as speech."""
    return (np.abs(audio.reshape(-1, 512)).mean(axis=1) > 0.01).astype(np.float32)


def test_chunks_cover_audio_exactly_and_cut_in_silence(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "CHUNK_SECONDS", 10)
    monkeypatch.setattr(main, "get_vad_model", lambda: energy_vad)
    samples = speech_like(47)
    path = tmp_path / "long.wav"
    path.write_bytes(wav_bytes(samples))

    chunks = list(main.iter_audio_chunks(path))

    assert len(chunks) >= 5
    expected_offset = 0
    for offset, chunk in chunks:
        assert offset == expected_offset
        assert len(chunk) <= 10 * RATE
        expected_offset += len(chunk)
    assert expected_offset == len(samples)
    assert all(len(chunk) >= 5 * RATE for _, chunk in chunks[:-1])
    joined = np.concatenate([chunk for _, chunk in chunks])
    np.testing.assert_array_equal(joined, samples.astype(np.float32) / 32768.0)
    for offset, _ in chunks[1:]:
        assert (offset / RATE) % 3 == pytest.approx(2.5, abs=0.05), f"cut at {offset / RATE:.2f}s is not mid-pause"


def test_cut_point_search_does_not_modify_audio():
    samples = speech_like(11).astype(np.float32) / 32768.0  # ends inside a tone
    original = samples.copy()
    main.quiet_cut_point(samples)
    np.testing.assert_array_equal(samples, original)


def test_long_recording_timestamps_follow_original_timeline(fake_model, tmp_dir, monkeypatch):
    monkeypatch.setattr(main, "CHUNK_SECONDS", 10)
    response = transcribe(wav_bytes(speech_like(47)))

    assert response.status_code == 200
    body = response.json()
    assert body["duration"] == 47.0
    assert len(fake_model.calls) >= 5
    assert sum(call["samples"] for call in fake_model.calls) == 47 * RATE
    assert body["segments"][0]["start"] == 0.0
    assert body["segments"][-1]["end"] == 47.0
    for previous, current in zip(body["segments"], body["segments"][1:]):
        assert current["start"] == pytest.approx(previous["end"], abs=0.01)
    assert body["text"].startswith("Part 1a. Part 1b. Part 2a.")
    assert list(tmp_dir.iterdir()) == []


def test_language_detected_once_and_reused_for_later_chunks(fake_model, monkeypatch):
    monkeypatch.setattr(main, "CHUNK_SECONDS", 10)
    transcribe(wav_bytes(speech_like(25)))
    languages = [call["language"] for call in fake_model.calls]
    assert len(languages) >= 3
    assert languages == [None] + ["en"] * (len(languages) - 1)


def test_segment_timestamps_are_ordered_and_within_audio(fake_model):
    fake_model.segments = [
        SimpleNamespace(start=-0.5, end=1.0, text=" a"),
        SimpleNamespace(start=0.8, end=0.5, text=" b"),
        SimpleNamespace(start=2.0, end=99.0, text=" c"),
    ]
    response = transcribe(wav_bytes(speech_like(3)))
    segments = response.json()["segments"]
    assert segments == [
        {"start": 0.0, "end": 1.0, "text": "a"},
        {"start": 1.0, "end": 1.0, "text": "b"},
        {"start": 2.0, "end": 3.0, "text": "c"},
    ]


def test_rejects_audio_over_duration_limit(fake_model, tmp_dir, monkeypatch):
    monkeypatch.setattr(main, "MAX_AUDIO_SECONDS", 10)
    response = transcribe(wav_bytes(speech_like(12)))
    assert response.status_code == 413
    assert "minute limit" in response.json()["detail"]
    assert fake_model.calls == []
    assert list(tmp_dir.iterdir()) == []


def test_duration_limit_ignores_overstated_mp3_metadata(fake_model, monkeypatch):
    # Without a Xing header FFmpeg estimates VBR duration from the first (silent, low-bitrate) frames.
    samples = speech_like(9)
    samples[: 6 * RATE] = 0
    content = vbr_mp3_without_xing_header(samples)
    with av.open(io.BytesIO(content)) as container:
        assert container.duration / av.time_base > 15

    monkeypatch.setattr(main, "MAX_AUDIO_SECONDS", 12)
    response = transcribe(content, name="speech.mp3")
    assert response.status_code == 200
    assert 8 < response.json()["duration"] < 10


def test_truncated_wav_transcribes_available_audio(fake_model):
    content = wav_bytes(speech_like(3))
    response = transcribe(content[: len(content) - RATE * 2])
    assert response.status_code == 200
    assert response.json()["duration"] == 2.0


def test_audio_without_speech_reports_no_language(fake_model):
    fake_model.segments = []
    response = transcribe(wav_bytes(np.zeros(RATE * 2, dtype=np.int16)))
    assert response.status_code == 200
    assert response.json() == {
        "language": None,
        "language_probability": None,
        "duration": 2.0,
        "text": "",
        "segments": [],
    }


def test_request_waiting_too_long_for_a_slot_returns_503(fake_model, tmp_dir, monkeypatch):
    monkeypatch.setattr(main, "_transcription_slots", asyncio.Semaphore(0))
    monkeypatch.setattr(main, "QUEUE_TIMEOUT_SECONDS", 0.05)
    response = transcribe(wav_bytes(speech_like(1)))
    assert response.status_code == 503
    assert fake_model.calls == []
    assert list(tmp_dir.iterdir()) == []


def test_client_disconnected_detects_closed_and_open_connections():
    async def closed():
        return {"type": "http.disconnect"}

    async def still_open():
        await asyncio.sleep(10)

    assert asyncio.run(main.client_disconnected(SimpleNamespace(receive=closed))) is True
    assert asyncio.run(main.client_disconnected(SimpleNamespace(receive=still_open))) is False


def test_declared_oversized_request_is_rejected_before_reading_body(fake_model, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 1000)
    response = transcribe(wav_bytes(speech_like(5)))
    assert response.status_code == 413
    assert "MB limit" in response.json()["detail"]
    assert fake_model.calls == []
