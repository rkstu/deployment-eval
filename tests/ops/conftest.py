"""Fixtures for the ops tests: no network, no key, no paid calls.

`base_log` is a real Inspect log from `mockllm/model`; `make_log` copies it into a results
tree and rewrites its model calls to look like OpenRouter's (gen- ids, usage.cost,
provider, service_tier), with an optional judge call per sample. `stub_api` points the ops
scripts at a local HTTP server instead of openrouter.ai.
"""

import http.server
import json
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ops"))
sys.path.insert(0, str(ROOT / "src"))

JUDGE = "openrouter/openai/gpt-4o-mini"


@pytest.fixture(scope="session")
def base_log(tmp_path_factory):
    from inspect_ai import Task, eval as inspect_eval
    from inspect_ai.dataset import Sample
    from inspect_ai.scorer import match
    from inspect_ai.solver import generate
    task = Task(dataset=[Sample(input=f"q{i}", target="x", id=i) for i in range(3)], solver=generate(), scorer=match())
    [log] = inspect_eval(task, model="mockllm/model", log_dir=str(tmp_path_factory.mktemp("mock")), display="none")
    assert log.status == "success"
    return Path(log.location)


@pytest.fixture
def make_log(base_log):
    from inspect_ai.log import EvalError, read_eval_log, write_eval_log
    from inspect_ai.model import ModelCall

    def make(dest, tag="a", cost=0.01, judge_cost=None, tier="flex", status=None, errors=(), when=None):
        """Write a log at dest. errors: messages set as sample errors on the first samples."""
        log = read_eval_log(str(base_log))
        if status:
            log.status = status
        for i, s in enumerate(log.samples):
            new_events = []
            for ev in s.events:
                new_events.append(ev)
                if ev.event != "model":
                    continue
                ev.call = ModelCall(request={"model": "x"}, response={
                    "id": f"gen-{tag}-t{i}", "provider": "P", "service_tier": tier, "usage": {"cost": cost}}, time=2.0)
                if when:
                    ev.timestamp = when
                if judge_cost is not None:
                    j = ev.model_copy(deep=True)
                    j.model = JUDGE
                    j.call = ModelCall(request={"model": "j"}, response={
                        "id": f"gen-{tag}-j{i}", "provider": "OpenAI", "usage": {"cost": judge_cost}})
                    new_events.append(j)
            s.events = new_events
            if i < len(errors):
                s.error = EvalError(message=errors[i], traceback="", traceback_ansi="")
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        write_eval_log(log, str(dest))
        return dest
    return make


class _Handler(http.server.BaseHTTPRequestHandler):
    routes = {}   # path -> (status, body dict, delay seconds)
    seen = []     # (path, Authorization header)

    def do_GET(self):
        _Handler.seen.append((self.path, self.headers.get("Authorization")))
        status, body, delay = _Handler.routes.get(self.path.split("?")[0], (404, {"error": "no route"}, 0))
        time.sleep(delay)
        payload = json.dumps(body).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):  # client timed out first
            pass

    def log_message(self, *args):
        pass


@pytest.fixture
def stub_api(monkeypatch):
    import _ops
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _Handler.routes, _Handler.seen = {}, []
    monkeypatch.setattr(_ops, "API", f"http://127.0.0.1:{server.server_port}/api/v1")
    yield _Handler
    server.shutdown()
