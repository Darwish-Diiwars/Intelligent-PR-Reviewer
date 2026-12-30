import json, os
os.environ["LLM_PROVIDER"] = "mock"
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)
PR = [json.loads(l) for l in open("data/sample_prs.jsonl")][0]


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_review_variant_c():
    r = client.post("/review", json={"repo": PR["repo"], "title": PR["title"], "diff": PR["diff"],
                                     "files": PR["files"], "variant": "C"})
    assert r.status_code == 200
    body = r.json()
    assert body["variant"] == "C" and len(body["comments"]) == 1
    assert body["meta"]["dropped_by_validator"] == 1


def test_bad_inputs():
    assert client.post("/review", json={"diff": "x", "variant": "Z"}).status_code == 400
    assert client.post("/review", json={"diff": "  ", "variant": "A"}).status_code == 400
