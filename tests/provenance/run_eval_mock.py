"""Run src/run_eval.py on a test config and a mock model (tests/provenance only).

Environment:
  DEPLOYMENT_EVAL_CONFIG_DIR  directory holding models/benchmarks/experiment.yaml
  PROVENANCE_REPO             git repo whose state run_eval records (default: this repo)
  TESTMOCK_DELAY              seconds each testmock/model call sleeps
  TESTMOCK_ERROR              message each testmock/model call raises
  TESTMOCK_REPLY              fixed text each testmock/model call returns (a mock LLM judge's verdict)
"""

import asyncio
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from inspect_ai.model import modelapi  # noqa: E402
from inspect_ai.model._providers.mockllm import MockLLM  # noqa: E402

import utils.config as config  # noqa: E402
import utils.provenance as provenance  # noqa: E402


@modelapi(name="testmock")
def testmock():
    class TestMock(MockLLM):
        async def generate(self, *args, **kwargs):
            await asyncio.sleep(float(os.environ.get("TESTMOCK_DELAY", "0")))
            if os.environ.get("TESTMOCK_ERROR"):
                raise RuntimeError(os.environ["TESTMOCK_ERROR"])
            if os.environ.get("TESTMOCK_REPLY"):
                from inspect_ai.model import ModelOutput
                return ModelOutput.from_content(model="model", content=os.environ["TESTMOCK_REPLY"])
            return await super().generate(*args, **kwargs)
    return TestMock


def setup(config_dir=None, repo=None):
    """Point utils.config at `config_dir` and utils.provenance at `repo` (until config.py reads the env var itself)."""
    config_dir = config_dir or os.environ.get("DEPLOYMENT_EVAL_CONFIG_DIR")
    if config_dir:
        config._load = lambda name: yaml.safe_load((Path(config_dir) / f"{name}.yaml").read_text()) or {}
    repo = repo or os.environ.get("PROVENANCE_REPO")
    if repo:
        provenance.ROOT = Path(repo)


if __name__ == "__main__":
    setup()
    import run_eval
    sys.exit(run_eval.main())
