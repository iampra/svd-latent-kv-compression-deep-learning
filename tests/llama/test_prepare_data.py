import argparse
import hashlib
import json

import pytest

from runner.prepare_llama_data import calibration_blocks, evaluation_blocks, prepare, write_pair
from schemas import ExperimentConfig


class FixtureTokenizer:
    """Test-only deterministic tokenizer; never used by the preparation CLI."""
    def __call__(self, text, add_special_tokens, truncation):
        assert add_special_tokens is False
        assert truncation is False
        return {"input_ids": [int(t) for t in text.split()]}


def test_unique_seeded_calibration_windows_and_short_documents():
    documents = [(0, "1 2"), (1, "1 2 3 4 5 6 7 8"),
                 (2, "1 2 3 4 5 6 7 8"), (3, "9 10 11 12 13 14 15 16")]
    first = calibration_blocks(iter(documents), FixtureTokenizer(), 4, 2, 11)
    second = calibration_blocks(iter(documents), FixtureTokenizer(), 4, 2, 11)
    assert first == second
    blocks, provenance = first
    assert [p["record_index"] for p in provenance] == [1, 3]
    assert all(len(block) == 4 for block in blocks)
    assert provenance[0]["text_sha256"] == hashlib.sha256(documents[1][1].encode()).hexdigest()
    with pytest.raises(ValueError, match="Only 2"):
        calibration_blocks(iter(documents), FixtureTokenizer(), 4, 3, 11)


def test_evaluation_windows_full_subset_and_short_tail():
    text = " ".join(str(i) for i in range(11))
    full, total = evaluation_blocks(text, FixtureTokenizer(), 4, 0)
    assert total == 11
    assert full == [[0, 1, 2, 3], [4, 5, 6, 7]]
    subset, _ = evaluation_blocks(text, FixtureTokenizer(), 4, 1)
    assert subset == full[:1]
    with pytest.raises(ValueError, match="contains 2"):
        evaluation_blocks(text, FixtureTokenizer(), 4, 3)


def test_output_format_provenance_hashes_and_preserving_existing_files(tmp_path):
    config = ExperimentConfig("test-fixture", "0" * 40, sequence_length=4)
    metadata = {"calibration": {"pool_seed": 0}, "evaluation": {"requested_blocks": 1}}
    write_pair(tmp_path, config, [[1, 2, 3, 4]], [[5, 6, 7, 8]], metadata)
    calibration = json.loads((tmp_path / "calibration.json").read_text())
    heldout = json.loads((tmp_path / "heldout.json").read_text())
    manifest = json.loads((tmp_path / "preparation_manifest.json").read_text())
    assert calibration["input_ids"] == [[1, 2, 3, 4]]
    assert calibration["tokenizer"]["revision"] == "0" * 40
    assert heldout["split"] == "test:prefix-subset"
    for name, digest in manifest["file_sha256"].items():
        assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == digest
    before = (tmp_path / "calibration.json").read_bytes()
    with pytest.raises(ValueError, match="already exist"):
        write_pair(tmp_path, config, [[9] * 4], [[10] * 4], metadata)
    assert (tmp_path / "calibration.json").read_bytes() == before
    with pytest.raises(ValueError, match="overlap"):
        write_pair(tmp_path / "overlap", config, [[1] * 4], [[1] * 4], metadata)


def test_prepare_rejects_too_small_calibration_pool_before_network(tmp_path):
    args = argparse.Namespace(model="1b", output_root=tmp_path, calibration_blocks=8, evaluation_blocks=16, seed=0)
    with pytest.raises(ValueError, match="more than 8"):
        prepare(args)
