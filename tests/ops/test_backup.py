import backup


def tree(root):
    for rel, data in [("gpt/truthfulqa/L0/session-1/a.eval", b"one"),
                      ("gpt/llm_rules/L0#r2/session-1/b.eval", b"two"),
                      ("gpt/truthfulqa/L0/session-2/c.eval", b"other session")]:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


def test_manifest_detects_changed_and_missing(tmp_path):
    tree(tmp_path)
    m = backup.write_manifest(tmp_path, 1)
    lines = m.read_text().splitlines()
    assert len(lines) == 2 and not any("session-2" in line for line in lines)
    assert backup.verify(m, tmp_path) == []
    (tmp_path / "gpt/truthfulqa/L0/session-1/a.eval").write_bytes(b"one!")
    (tmp_path / "gpt/llm_rules/L0#r2/session-1/b.eval").unlink()
    assert sorted(backup.verify(m, tmp_path)) == ["changed gpt/truthfulqa/L0/session-1/a.eval",
                                                  "missing gpt/llm_rules/L0#r2/session-1/b.eval"]


def test_rsync_then_verify_target(tmp_path):
    src, dst = tmp_path / "results", tmp_path / "backup"
    tree(src)
    assert backup.main(["--session", "1", "--results", str(src), "--target", str(dst)]) == 0
    assert (dst / "gpt/truthfulqa/L0/session-2/c.eval").exists()
    (dst / "gpt/truthfulqa/L0/session-1/a.eval").write_bytes(b"corrupt")
    assert backup.main(["--session", "1", "--results", str(src), "--target", str(dst), "--verify-only"]) == 1
    (src / "gpt/truthfulqa/L0/session-1/a.eval").write_bytes(b"changed after close")
    assert backup.main(["--session", "1", "--results", str(src), "--target", str(dst)]) == 1
