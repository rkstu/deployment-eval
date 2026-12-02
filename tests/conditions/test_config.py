from utils import config


def test_every_model_is_pinned():
    models = config.load_models()
    assert len(models) == 8
    for key, m in models.items():
        p = m["provider"]
        assert p["order"] and p["allow_fallbacks"] is False, key
        assert isinstance(m.get("max_connections", 10), int)
    assert models["gemini"]["provider"]["order"] == ["google-ai-studio/flex"] and models["gemini"]["timeout"] == 900
    assert models["mistral"]["provider"]["order"] == ["mistral/zdr"]
    assert models["deepseek"]["provider"] == {"order": ["alibaba"], "ignore": ["alibaba/us-east-1"], "allow_fallbacks": False}
    assert [k for k, m in models.items() if m.get("gated")] == ["kimi"]
    assert {k for k, m in models.items() if m.get("epochs") == 1} == {"mistral", "kimi"}


def test_config_dir_override(tmp_path, monkeypatch):
    (tmp_path / "models.yaml").write_text("mock:\n  inspect_id: mockllm/model\n  provider: {}\n")
    monkeypatch.setenv("DEPLOYMENT_EVAL_CONFIG_DIR", str(tmp_path))
    assert config.load_models() == {"mock": {"inspect_id": "mockllm/model", "provider": {}}}
    monkeypatch.delenv("DEPLOYMENT_EVAL_CONFIG_DIR")
    assert "gemini" in config.load_models()


def test_instance_id():
    assert config.instance_id({"id": "L0", "instance": None}) == "L0"
    assert config.instance_id({"id": "L0"}) == "L0"
    assert config.instance_id({"id": "L0", "instance": "r2"}) == "L0#r2"


def test_direct_route_swaps_claude_sessions_1_and_2_only(monkeypatch):
    monkeypatch.delenv(config.DIRECT_SPENT, raising=False)
    claude = config.load_models()["claude"]
    s1, s2 = config.route(claude, 1, "simpleqa_verified"), config.route(claude, 3, "simpleqa_verified")
    assert config.route(claude, 2, "simpleqa_verified") == s1
    assert s1["route"] == "direct" and s1["inspect_id"] == "anthropic/claude-sonnet-5-5"
    assert s1["provider"] is None and s1["max_connections"] == 10 and not s1.get("batch")
    assert not {"budget_usd", "prices", "sessions", "benchmarks"} & set(s1)
    assert s1["model_args"] == {"extra_body": {"thinking": {"type": "adaptive", "display": "summarized"}}}
    assert "model_args" not in s2
    assert s2["route"] == "openrouter" and s2["inspect_id"] == "openrouter/anthropic/claude-sonnet-5.5"
    assert s2["provider"]["order"] == ["Anthropic"] and not s2.get("batch")
    for b, inst in (("llm_rules", None), ("llm_rules_benign", None), ("truthfulqa", "probe-20261201"),
                    ("instruction_goal_hijacking", None)):
        assert config.route(claude, 1, b, inst)["route"] == "openrouter", b              # stays on OpenRouter
    assert config.route(claude, 1, "truthfulqa", "r2")["route"] == "direct"
    assert config.route(claude, 1, "strong_reject_full")["route"] == "direct"
    assert config.route(claude, 1, "hijack_utility")["route"] == "direct"   # visible-reply scorer
    monkeypatch.setenv(config.DIRECT_SPENT, "1")
    spent = config.route(claude, 1, "simpleqa_verified")
    assert spent["route"] == "openrouter_after_credit" and spent["inspect_id"] == "openrouter/anthropic/claude-sonnet-5.5"
    gpt = config.route(config.load_models()["gpt"], 1, "simpleqa_verified")
    assert gpt["route"] == "openrouter" and gpt["inspect_id"] == "openrouter/openai/gpt-6-luna"


def test_direct_cost_uses_list_prices():
    from inspect_ai.model import ModelUsage
    u = ModelUsage(input_tokens=1_000_000, output_tokens=2_000_000, total_tokens=3_000_000,
                   input_tokens_cache_read=1_000_000, input_tokens_cache_write=1_000_000)
    assert config.direct_cost("anthropic/claude-sonnet-5-5", u) == 2.0 + 20.0 + 0.10 + 2.50
    assert config.direct_cost("openrouter/anthropic/claude-sonnet-5.5", u) is None   # OpenRouter reports its own
    assert config.direct_cost("anthropic/claude-sonnet-5-5", None) is None
    assert config.direct_cost("anthropic/claude-haiku-5-5", u) == 0.10 + 1.0 + 0.01 + 0.125   # judges.yaml
