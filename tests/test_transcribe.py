import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main

client = TestClient(main.app)

WAV_BYTES = b"RIFF" + b"\x24\x00\x00\x00" + b"WAVE" + b"\x00" * 32


class FakeModel:
    def __init__(self, error=None):
        self.error = error
        self.calls = 0
        self.seen_temp_files = []

    def transcribe(self, audio):
        self.calls += 1
        self.seen_temp_files = list(Path(tempfile.gettempdir()).iterdir())
        if self.error:
            raise self.error
        segments = [
            SimpleNamespace(start=0.0, end=1.234, text=" Hello there."),
            SimpleNamespace(start=1.234, end=2.5, text=" How are you?"),
        ]
        info = SimpleNamespace(language="en", language_probability=0.9876, duration=2.5)
        return iter(segments), info


@pytest.fixture
def tmp_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(main, "get_model", lambda: model)
    monkeypatch.setattr(main, "decode_audio", lambda path: np.zeros(16000, dtype=np.float32))
    return model


def transcribe(name="speech.wav", content=WAV_BYTES):
    return client.post("/transcribe", files={"file": (name, content, "application/octet-stream")})


def test_returns_language_text_and_segments(fake_model, tmp_dir):
    response = transcribe()
    assert response.status_code == 200
    assert response.json() == {
        "language": "en",
        "language_probability": 0.988,
        "duration": 2.5,
        "text": "Hello there. How are you?",
        "segments": [
            {"start": 0.0, "end": 1.23, "text": "Hello there."},
            {"start": 1.23, "end": 2.5, "text": "How are you?"},
        ],
    }


def test_temp_file_exists_during_transcription_and_is_removed_after(fake_model, tmp_dir):
    transcribe()
    assert len(fake_model.seen_temp_files) == 1
    assert list(tmp_dir.iterdir()) == []


def test_reuses_validation(fake_model):
    response = transcribe("notes.txt", b"hello")
    assert response.status_code == 415
    assert fake_model.calls == 0


def test_corrupt_audio_returns_422(fake_model, tmp_dir, monkeypatch):
    def broken_decode(path):
        raise ValueError("invalid data")

    monkeypatch.setattr(main, "decode_audio", broken_decode)
    response = transcribe()
    assert response.status_code == 422
    assert "could not be decoded" in response.json()["detail"]
    assert fake_model.calls == 0
    assert list(tmp_dir.iterdir()) == []


def test_audio_without_samples_returns_422(fake_model, monkeypatch):
    monkeypatch.setattr(main, "decode_audio", lambda path: np.zeros(0, dtype=np.float32))
    response = transcribe()
    assert response.status_code == 422


def test_model_failure_returns_500(fake_model, tmp_dir):
    fake_model.error = RuntimeError("inference crashed")
    response = transcribe()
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
    assert loads == [(("base",), {"device": "cpu", "compute_type": "int8"})]
