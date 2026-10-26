"""Record the exact deterministic expanded test selection and token-ID hashes."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from data.sources import WIKITEXT2
from research.common import file_hash,write_json
from research.static_followup import windows
from research.export_static import OUT,BUNDLE


def run(already_running=False):
    torch.set_num_threads(1)
    selected=windows()
    prior_path=Path("results/research/math-parent-cpu/manifest.json")
    prior=json.loads(prior_path.read_text())["data"]["evaluation"]["window_indices"]
    excluded=sorted({i//8 for i in prior})
    def digest(row):return hashlib.sha256(json.dumps(row.tolist(),separators=(",",":")).encode()).hexdigest()
    source=json.loads(Path("data/manifests/wikitext2_test.json").read_text())
    bundle=json.loads((BUNDLE/"manifest.json").read_text())
    result={"source":WIKITEXT2,"raw_text_sha256":source["sha256"],
        "tokenizer_model_id":bundle["provenance"]["model_id"],"tokenizer_revision":bundle["provenance"]["revision"],
        "sequence_length":1024,"all_windows":len(selected),"primary_unseen_windows":len(selected)-len(excluded),
        "excluded_overlapping_windows":excluded,"prior_pilot_manifest_sha256":file_hash(prior_path),
        "window_token_id_hashes":{str(i):digest(row) for i,row in enumerate(selected)},
        "recorded_after_first_quality_condition_started":already_running,
        "scope":"deterministically recomputed pinned input; raw-text hash verified by loader on every worker load; human verification pending"}
    write_json(OUT/"dataset_manifest.json",result)
    print(json.dumps({"windows":len(selected),"unseen":result["primary_unseen_windows"],"excluded":excluded}))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--already-running",action="store_true")
    run(parser.parse_args().already_running)
