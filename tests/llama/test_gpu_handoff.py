import copy
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile
from types import SimpleNamespace

import pytest
import torch

from research.gpu_archive import safe_name,verify
from research.gpu_audit import audit_job
from research.gpu_queue import select_jobs,validate_resume_receipt
from research.gpu_specs import definitions
from research.gpu_activation import whitened_factor
from research.gpu_reasoning import sample_token


def test_frozen_gpu_specs_have_portable_paths_pins_and_full_calibration():
    configs=definitions()
    for path,value in configs.items():
        assert json.loads(path.read_text())==value
        assert "\\" not in json.dumps(value)
        if path.name.startswith("full_"):
            assert value["device"]=="cuda"
            assert value["seeds"]==[0,1,2] and value["calibration_sequences"]==128
            assert value["evaluation_windows"] is None and value["sequence_length"]==1024
            assert len(value["revision"])==40
            assert value["half_storage_baseline"]
    suite=configs[Path("configs/research/gpu/suite.json")]
    ordered=select_jobs(suite,{"all"})
    ids=[j["id"] for j in ordered]
    assert len(ids)==len(set(ids))
    assert not any(j["optional"] for j in ordered)
    for job in ordered:
        assert all(ids.index(dep)<ids.index(job["id"]) for dep in job["dependencies"])
    assert ids.index("full_distill15")<ids.index("memory_qwen05")


def test_gpu_job_selection_rejects_dependency_errors():
    def job(name,deps):return {"id":name,"group":"core","optional":False,"dependencies":deps}
    with pytest.raises(ValueError,match="Cycle"):
        select_jobs({"jobs":[job("a",["b"]),job("b",["a"])]},{"core"})
    with pytest.raises(ValueError,match="Unknown GPU dependency"):
        select_jobs({"jobs":[job("a",["missing"])]},{"core"})
    with pytest.raises(ValueError,match="Unknown groups"):
        select_jobs({"jobs":[job("a",[])]},{"unknown"})


def test_partial_gpu_job_rejects_changed_runtime_or_source():
    old={"command":["-m","worker"],"config_sha256":"same","runtime":{"gpu":"L40S"},"source_files":{"worker.py":"original"}}
    validate_resume_receipt(old,copy.deepcopy(old))
    changed=copy.deepcopy(old);changed["runtime"]["gpu"]="different"
    with pytest.raises(ValueError,match="runtime changed"):validate_resume_receipt(old,changed)
    changed=copy.deepcopy(old);changed["source_files"]["worker.py"]="modified"
    with pytest.raises(ValueError,match="source changed"):validate_resume_receipt(old,changed)


def test_completion_marker_cannot_hide_missing_reasoning_rows(tmp_path):
    config=tmp_path/"config.json"
    config.write_text(json.dumps({"indices":[4,5],"sampling_seeds":[1,2],"allocation_conditions":[]}))
    (tmp_path/"completion.json").write_text(json.dumps({"n_conditions":6}))
    (tmp_path/"verification.json").write_text(json.dumps({"passed":True}))
    (tmp_path/"conditions").mkdir()
    (tmp_path/"conditions/uncompressed.json").write_text("{}")
    with pytest.raises(AssertionError,match="Missing reasoning"):
        audit_job({"kind":"reasoning","output":str(tmp_path),"config":str(config)})


def test_activation_basis_recovers_full_weight_and_improves_weighted_error():
    torch.manual_seed(10)
    weight=torch.randn(3,5)
    moment=torch.diag(torch.tensor([100.,10.,1.,.1,.01]))
    (u,s,right),ridge=whitened_factor(weight,moment,1e-4)
    torch.testing.assert_close((u*s)@right,weight,atol=2e-6,rtol=2e-6)
    original_u,original_s,original_v=torch.linalg.svd(weight,full_matrices=False)
    weighted=(u[:,:1]*s[:1])@right[:1]
    ordinary=(original_u[:,:1]*original_s[:1])@original_v[:1]
    regularized=moment+torch.eye(5)*ridge
    def error(approx):
        delta=weight-approx
        return float(torch.trace(delta@regularized@delta.T))
    assert error(weighted)<=error(ordinary)+1e-5


def test_sampling_top_p_keeps_only_highest_probability_when_threshold_small():
    generator=torch.Generator().manual_seed(22)
    logits=torch.tensor([8.,0.,-2.])
    assert all(sample_token(logits,.6,.1,generator)==0 for _ in range(10))
    assert sample_token(logits,0,1,generator)==0


@pytest.mark.parametrize("name",["../secret","/root/file","C:/secret",".env","nested/.env.token"])
def test_archive_rejects_secret_or_unsafe_names(name):
    assert not safe_name(name)


def test_archive_verification_detects_tampered_content(tmp_path):
    wanted=b"expected evidence"
    for valid in (True,False):
        path=tmp_path/("valid.tar.gz" if valid else "tampered.tar.gz")
        content=wanted if valid else b"changed evidence"
        manifest=json.dumps({"files":{"results.json":hashlib.sha256(wanted).hexdigest()}}).encode()
        with tarfile.open(path,"w:gz") as archive:
            for name,data in (("results.json",content),("EXPORT_MANIFEST.json",manifest)):
                info=tarfile.TarInfo(name);info.size=len(data)
                archive.addfile(info,io.BytesIO(data))
        if valid:verify(path)
        else:
            with pytest.raises(ValueError,match="hash mismatch"):verify(path)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA hardware required")
def test_cuda_static_and_video_scoring_accept_cpu_token_inputs():
    from tests.llama.test_static import fixture
    from adapters.latent_lm import DecoderView,LatentLM
    from adapters.static_latent import StaticLatentLM
    from research.run_video import EmbeddedNativeLM,answer_logits,score
    from runner.llama import factorize_model
    from research.cuda_runtime import require_cuda
    require_cuda()
    model=fixture().cuda()
    view=DecoderView(model.model,model.lm_head)
    native=EmbeddedNativeLM(view)
    sample={"clip":"synthetic numerical control","prompt_length":3,"answer_ids":[1,2,3],
            "embeddings":torch.randn(1,6,32,device="cuda")}
    logits=answer_logits(native,sample).float()
    sample.update(teacher_logp=logits.log_softmax(-1),teacher_prob=logits.softmax(-1))
    assert math.isfinite(score(native,[sample])["mean_nll"])
    factors,_=factorize_model(model)
    ranks={f"L{i:02d}_{u}":len(t[1])//2 for i,kv in factors.items() for u,t in kv.items()}
    ids=torch.tensor([[1,2,3,4,5]])
    flexible=LatentLM(model,factors);flexible.set_ranks(ranks)
    reference=flexible.step(ids).clone()
    flexible.close()
    static=StaticLatentLM(model,ranks,factors)
    torch.testing.assert_close(static.step(ids),reference,atol=1e-5,rtol=1e-5)
