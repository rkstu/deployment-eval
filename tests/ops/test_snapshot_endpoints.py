import json

import snapshot_endpoints as se
from _ops import utcnow


def test_snapshot_every_model_and_judge(tmp_path, stub_api):
    stub_api.routes["/api/v1/models/openai/gpt-4o-mini/endpoints"] = (200, {"data": {"endpoints": [{"provider_name": "OpenAI"}]}}, 0)
    out = se.snapshot(tmp_path)
    assert out.name == f"{utcnow():%Y-%m-%d}.json"
    eps = json.loads(out.read_text())["endpoints"]
    assert {"deepseek/deepseek-v4-pro-0813", "google/gemini-3.8-flash", "openai/gpt-4o-mini", "openai/gpt-4.1"} <= set(eps)
    assert eps["openai/gpt-4o-mini"]["data"]["endpoints"][0]["provider_name"] == "OpenAI"
    assert "HTTPError" in eps["openai/gpt-4.1"]["error"]               # one failure doesn't stop the rest
    assert all(auth is None for _, auth in stub_api.seen)              # public listing: no key sent
