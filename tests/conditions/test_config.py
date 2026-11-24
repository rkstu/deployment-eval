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
