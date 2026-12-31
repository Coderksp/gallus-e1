import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api import main

client = TestClient(main.app)


def photo():
    buffer = io.BytesIO()
    Image.new("RGB", (300, 200), "brown").save(buffer, "JPEG")
    return {"file": ("photo.jpg", buffer.getvalue(), "image/jpeg")}


@pytest.fixture
def model(tmp_path, monkeypatch):
    """Pretend a model exists; tests set the scores it returns."""
    path = tmp_path / "model.onnx"
    path.touch()
    monkeypatch.setattr(main, "MODEL_PATH", path)

    def set_scores(scores):
        monkeypatch.setattr(main, "predict", lambda batch: np.array(scores))

    return set_scores


def test_home_page_loads():
    assert client.get("/").status_code == 200


def test_says_so_when_there_is_no_model(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MODEL_PATH", tmp_path / "missing.onnx")
    assert client.post("/predict", files=photo()).status_code == 503


@pytest.mark.parametrize("index,name", list(enumerate(main.CLASSES)))
def test_returns_advice_for_each_class(model, index, name):
    scores = [0.02] * 4
    scores[index] = 0.94
    model(scores)
    body = client.post("/predict", files=photo()).json()
    assert body["result"] == name
    assert body["advice"]["steps"]


def test_low_confidence_is_unsure(model):
    model([0.4, 0.3, 0.2, 0.1])
    assert client.post("/predict", files=photo()).json()["result"] == "unsure"


def test_rejects_a_file_that_is_not_a_photo(model):
    files = {"file": ("notes.txt", b"hello", "text/plain")}
    assert client.post("/predict", files=files).status_code == 400


def test_prepare_shape():
    assert main.prepare(photo()["file"][1]).shape == (1, 3, main.SIZE, main.SIZE)


def test_returns_tamil_advice_alongside_english(model):
    model([0.94, 0.02, 0.02, 0.02])
    body = client.post("/predict", files=photo()).json()
    assert body["advice_ta"]["title"] == main.ADVICE["translations"]["ta"]["results"]["cocci"]["title"]
    assert body["advice_ta"]["steps"]
    assert body["advice_ta"]["title"] != body["advice"]["title"]


def test_every_result_has_tamil_advice():
    english = main.ADVICE["results"]
    tamil = main.ADVICE["translations"]["ta"]["results"]
    assert set(tamil) == set(english)
    for name, advice in english.items():
        assert len(tamil[name]["steps"]) == len(advice["steps"])
        assert tamil[name]["urgency"] == advice["urgency"]


def test_home_page_has_a_tamil_language_switch():
    page = client.get("/").text
    assert '<select id="language"' in page
    assert "தமிழ்" in page
