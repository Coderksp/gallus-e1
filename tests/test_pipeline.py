"""Tests for the training pipeline. None of these need the real dataset."""
import hashlib
import io
import os
import threading
import zipfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image

from api import main as api
from ml import check_model, get_data


def make_zip(path, count, size=(800, 600)):
    with zipfile.ZipFile(path, "w") as bundle:
        for i in range(count):
            buffer = io.BytesIO()
            Image.new("RGB", size, (i * 9 % 255, 90, 60)).save(buffer, "JPEG")
            bundle.writestr(f"folder/photo{i}.JPG", buffer.getvalue())
        bundle.writestr("folder/broken.jpg", b"not a photo")
        bundle.writestr("folder/notes.txt", b"ignore me")


def run_get_data(tmp_path, monkeypatch, md5=None):
    source, out = tmp_path / "source", tmp_path / "data"
    source.mkdir()
    make_zip(source / "pcrncd.zip", 10)
    real = hashlib.md5((source / "pcrncd.zip").read_bytes()).hexdigest()
    monkeypatch.setattr(get_data, "FILES", {"ncd": ("pcrncd.zip", md5 or real, 10)})
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=source))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr("sys.argv", ["get_data", "--out", str(out), "--base-url", url])
    try:
        get_data.main()
    finally:
        server.shutdown()
        server.server_close()
    return out


def test_get_data_shrinks_photos_and_cleans_up(tmp_path, monkeypatch):
    out = run_get_data(tmp_path, monkeypatch)
    photos = list((out / "ncd").glob("*.jpg"))
    assert len(photos) == 10
    assert max(Image.open(photos[0]).size) == get_data.MAX_SIDE
    assert [p.name for p in out.iterdir()] == ["ncd"]


def test_get_data_rejects_a_changed_file(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="checksum"):
        run_get_data(tmp_path, monkeypatch, md5="0" * 32)


def metrics(ncd_caught):
    matrix = [[9, 1, 0, 0], [0, 10, 0, 0], [0, 10 - ncd_caught, ncd_caught, 0], [1, 0, 0, 9]]
    classes = ["cocci", "healthy", "ncd", "salmo"]
    return {
        "test_images": 40,
        "accuracy": sum(matrix[i][i] for i in range(4)) / 40,
        "recall": {name: matrix[i][i] / 10 for i, name in enumerate(classes)},
        "classes": classes,
        "confusion_matrix": matrix,
    }


def test_gate_passes_a_good_model():
    text, failed = check_model.report(metrics(ncd_caught=8), 0.7)
    assert failed == []
    assert "| Newcastle disease | 10 | 80% | 2 | Pass |" in text


def test_gate_blocks_a_model_that_misses_one_disease():
    # Overall accuracy is still 80%, which is why accuracy alone is not enough.
    _, failed = check_model.report(metrics(ncd_caught=4), 0.7)
    assert failed == ["ncd"]


@pytest.mark.skipif(not api.MODEL_PATH.exists(), reason="no trained model")
def test_trained_model_runs_in_the_api():
    buffer = io.BytesIO()
    Image.new("RGB", (640, 480), "brown").save(buffer, "JPEG")
    scores = api.predict(api.prepare(buffer.getvalue()))
    assert scores.shape == (len(api.CLASSES),)
    assert np.isclose(scores.sum(), 1, atol=1e-4)


def test_pipeline_requires_the_model_it_just_trained():
    if os.getenv("REQUIRE_MODEL"):
        assert api.MODEL_PATH.exists()
