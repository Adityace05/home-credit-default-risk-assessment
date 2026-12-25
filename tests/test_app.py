import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Deployment"))
import app as web  # noqa: E402


def post(value):
    return web.app.test_client().post("/predict", data={"SK_ID_CURR": value})


def test_pages_load():
    client = web.app.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/home").status_code == 200


def test_bad_ids_are_rejected():
    assert post("abc").status_code == 400
    assert post("5").status_code == 400
    assert web.app.test_client().post("/predict", data={}).status_code == 400


def test_missing_database(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "FILES", tmp_path)
    assert post("100001").status_code == 503
