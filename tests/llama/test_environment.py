import os

from runner.environment import load_hf_token


def test_lowercase_token_loaded_without_exporting_other_values(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("OTHER_PRIVATE_SETTING", raising=False)
    path = tmp_path / ".env"
    path.write_text('hf_token="hf_test_fixture_only"\nOTHER_PRIVATE_SETTING=private\n', encoding="utf-8")
    assert load_hf_token(path)
    assert os.environ["HF_TOKEN"] == "hf_test_fixture_only"
    assert "OTHER_PRIVATE_SETTING" not in os.environ
    assert capsys.readouterr().out == ""


def test_existing_environment_token_takes_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "existing_test_fixture")
    path = tmp_path / ".env"
    path.write_text("HF_TOKEN=another_test_fixture\n", encoding="utf-8")
    assert load_hf_token(path)
    assert os.environ["HF_TOKEN"] == "existing_test_fixture"


def test_missing_file_does_not_set_a_token(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert not load_hf_token(tmp_path / "absent.env")
    assert "HF_TOKEN" not in os.environ
