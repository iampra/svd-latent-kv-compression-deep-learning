"""Check target likelihood agreement at the full 1024-token evaluation length."""
import gc
import json

import torch

from evaluation.nll import token_logprobs
from research.static_followup import setup,windows,lm_for
from research.export_static import BUNDLE,OUT
from research.common import write_json,file_hash,environment


@torch.inference_mode()
def run():
    setup()
    # Window 0 overlaps the old pilot and is excluded from the new primary set.
    ids=windows()[0]
    manifest=json.loads((BUNDLE/"manifest.json").read_text())
    checks={}
    for condition in ("energy_b50","loss_b50_seed0"):
        flexible=lm_for("flexible")
        flexible.set_ranks(manifest["conditions"][condition]["ranks"])
        reference=token_logprobs(flexible,ids,512).clone()
        flexible.close();del flexible;gc.collect()
        deployed=lm_for(condition)
        actual=token_logprobs(deployed,ids,512)
        maximum=float((actual-reference).abs().max())
        mean_error=abs(float(actual.double().mean()-reference.double().mean()))
        checks[condition]={"max_abs_target_logprob_error":maximum,"mean_nll_error":mean_error,
            "passed":maximum<=5e-4 and mean_error<=1e-4}
        del deployed,actual,reference;gc.collect()
        print(condition,checks[condition],flush=True)
    result={"passed":all(r["passed"] for r in checks.values()),"context":1024,"chunk":512,
        "window":0,"excluded_from_primary":True,"controls":checks,
        "max_abs_target_logprob_limit":5e-4,"mean_nll_error_limit":1e-4,
        "bundle_manifest_sha256":file_hash(BUNDLE/"manifest.json"),"environment":environment()}
    write_json(OUT/"long_context_verification.json",result)
    if not result["passed"]:raise AssertionError("Full-context target-likelihood parity failed")


if __name__=="__main__":run()
