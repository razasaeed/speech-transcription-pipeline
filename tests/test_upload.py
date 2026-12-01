import tempfile

import pytest
from fastapi.testclient import TestClient

from app import main

client = TestClient(main.app)

WAV_BYTES = b"RIFF" + b"\x24\x00\x00\x00" + b"WAVE" + b"\x00" * 32
MP3_BYTES = b"ID3" + b"\x00" * 64


@pytest.fixture
def tmp_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


def upload(name, content, content_type="application/octet-stream"):
    return client.post("/upload", files={"file": (name, content, content_type)})


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize(
    "name, content, fmt",
    [
        ("speech.wav", WAV_BYTES, "wav"),
        ("speech.mp3", MP3_BYTES, "mp3"),
        ("SPEECH.MP3", b"\xff\xfb\x90\x00" + b"\x00" * 64, "mp3"),
    ],
)
def test_accepts_valid_audio(name, content, fmt, tmp_dir):
    response = upload(name, content)
    assert response.status_code == 200
    assert response.json() == {"filename": name, "format": fmt, "size_bytes": len(content)}
    assert list(tmp_dir.iterdir()) == []


@pytest.mark.parametrize("name", ["notes.txt", "audio.flac", "noextension"])
def test_rejects_unsupported_extension(name):
    response = upload(name, WAV_BYTES)
    assert response.status_code == 415
    assert "WAV and MP3" in response.json()["detail"]


def test_rejects_content_not_matching_extension():
    response = upload("fake.wav", b"this is not audio at all")
    assert response.status_code == 415
    assert "not a valid WAV" in response.json()["detail"]


def test_rejects_mp3_content_with_wav_extension():
    response = upload("mislabeled.wav", MP3_BYTES)
    assert response.status_code == 415


def test_rejects_empty_file():
    response = upload("empty.wav", b"")
    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is empty."


def test_rejects_missing_file():
    response = client.post("/upload")
    assert response.status_code == 422


def test_rejects_oversized_file_and_cleans_up(tmp_dir, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 100)
    monkeypatch.setattr(main, "CHUNK_SIZE", 16)
    response = upload("big.wav", WAV_BYTES + b"\x00" * 200)
    assert response.status_code == 413
    assert "limit" in response.json()["detail"]
    assert list(tmp_dir.iterdir()) == []


def test_accepts_file_at_exact_size_limit(tmp_dir, monkeypatch):
    content = WAV_BYTES + b"\x00" * 20
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", len(content))
    response = upload("exact.wav", content)
    assert response.status_code == 200
    assert list(tmp_dir.iterdir()) == []
