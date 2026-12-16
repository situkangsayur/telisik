import os

os.environ["TELISIK_DUMMY"] = "1"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from telisik import detector  # noqa: E402

TEXT = " ".join(
    f"Sentence number {i} explains a small part of the method in plain words." for i in range(80)
)


def test_windows_keep_whole_sentences():
    wins = detector.make_windows(TEXT, 100)
    assert len(wins) > 3
    assert all(w.endswith(".") for w in wins)
    assert sum(len(w.split()) for w in wins) == len(TEXT.split())


def test_analyze_dummy_shares_sum_to_100():
    r = detector.analyze(TEXT, "dummy", "medium")
    assert abs(sum(r["share"].values()) - 100) < 0.2
    assert r["words"] == len(TEXT.split())


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TELISIK_DATA", str(tmp_path))
    from telisik import server
    monkeypatch.setattr(server, "DATA", tmp_path)
    return TestClient(server.app)


def test_check_and_history(client):
    r = client.post("/api/check", json={"text": TEXT, "backend": "dummy", "window": "medium"})
    assert r.status_code == 200, r.text
    cid = r.json()["id"]
    assert client.post(f"/api/history/{cid}/reference", json={"ref_ai": 98}).status_code == 200
    h = client.get(f"/api/history/{cid}").json()
    assert h["ref_ai"] == 98 and h["ref_name"] == "Pangram"
    assert client.get("/api/history").json()[0]["id"] == cid


def test_short_text_rejected(client):
    assert client.post("/api/check", json={"text": "too short", "backend": "dummy"}).status_code == 400


def test_token_required(client, monkeypatch):
    monkeypatch.setenv("TELISIK_TOKEN", "rahasia")
    assert client.get("/api/backends").status_code == 401
    assert client.get("/api/backends", headers={"Authorization": "Bearer rahasia"}).status_code == 200
    assert client.get("/api/info").status_code == 200  # info stays public
