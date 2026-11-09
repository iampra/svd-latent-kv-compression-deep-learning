"""CPU speech pilot: actual recordings, transcript NLL/WER, honest cache scope."""

import argparse
import io
import json
from pathlib import Path
import re
import time

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from adapters.whisper_self import CachedWhisper, WhisperSelfLatentLM
from allocation import RankOption, allocate, energy_options, uniform_ranks
from compression.svd import factorize
from evaluation.nll import token_logprobs
from research.common import environment, file_hash, paired_interval, write_json
from runner.environment import load_hf_token

MODEL = "openai/whisper-tiny"
REVISION = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
DATASET = "hf-internal-testing/librispeech_asr_dummy"
DATA_REVISION = "5be91486e11a2d616f4ec5db8d3fd248585ac07a"


def word_edits(reference, hypothesis):
    a, b = re.findall(r"[a-z0-9']+", reference.lower()), re.findall(r"[a-z0-9']+", hypothesis.lower())
    previous = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j]+1, current[-1]+1, previous[j-1]+(x != y)))
        previous = current
    return previous[-1], len(a)


@torch.inference_mode()
def greedy(lm, tokenizer, generation_config, max_tokens=64):
    prefix = tokenizer.prefix_tokens
    lm.reset()
    logits = lm.step(torch.tensor([prefix]))[0, -1]
    generated = []
    suppress = [t for t in (generation_config.suppress_tokens or []) if t >= 0]
    for i in range(max_tokens):
        scores = logits.clone()
        if suppress:
            scores[suppress] = -float("inf")
        if i == 0:
            scores[generation_config.begin_suppress_tokens or []] = -float("inf")
        token = int(scores.argmax())
        if token == tokenizer.eos_token_id:
            return tokenizer.decode(generated, skip_special_tokens=True), False
        generated.append(token)
        logits = lm.step(torch.tensor([[token]]))[0, -1]
    return tokenizer.decode(generated, skip_special_tokens=True), True


def score(lm, samples, processor, generation_config, generate=True, max_tokens=64):
    rows, total_loss, targets = [], 0.0, 0
    for sample in samples:
        lm.bind_audio(sample["encoded"])
        lp = token_logprobs(lm, sample["ids"], 128)
        loss = -lp.double().sum().item()
        lm.reset()
        lm.step(sample["ids"].view(1, -1))
        parts = lm.parts()
        row = {"id": sample["id"], "mean_nll": loss/lp.numel(), "nll_sum": loss,
               "n_tokens": lp.numel(), **parts}
        if generate:
            text, truncated = greedy(lm, processor.tokenizer, generation_config,max_tokens)
            edits, words = word_edits(sample["text"], text)
            row.update(reference=sample["text"], hypothesis=text, word_edits=edits,
                       reference_words=words, generation_truncated=truncated)
        rows.append(row)
        total_loss += loss
        targets += lp.numel()
    result = {"mean_nll": total_loss/targets, "total_nll": total_loss, "n_tokens": targets,
              "per_example": rows}
    if generate:
        result["wer"] = sum(r["word_edits"] for r in rows)/sum(r["reference_words"] for r in rows)
        result["truncated_generations"] = sum(r["generation_truncated"] for r in rows)
    return result


def run(output, device="cpu", data_config=None):
    device=torch.device(device)
    if device.type=="cuda":
        from research.cuda_runtime import require_cuda
        device=require_cuda()
    load_hf_token()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    spec = {"model_id": MODEL, "revision": REVISION, "dataset": DATASET, "data_revision": DATA_REVISION,
        "calibration_indices": {"0": [0, 1], "1": [2, 3], "2": [4, 5]}, "evaluation_indices": list(range(8, 16)),
        "budgets": [0.75, 0.5, 0.25], "rank_fractions": [0.25, 0.5, 0.75, 1.0], "generation_max_tokens": 64,
        "scope": "decoder self-attention KV only; cross-attention KV and audio encoder uncompressed",
        "evidence_limit": "real speech fixture, small same-corpus/speaker sample; not official LibriSpeech benchmark"}
    dataset_file="clean/validation-00000-of-00001.parquet"
    if device.type=="cuda":
        spec["device"]=str(device)
    if data_config:
        supplied=json.loads(Path(data_config).read_text())
        spec.update({key:supplied[key] for key in ("dataset","data_revision","calibration_indices","evaluation_indices")})
        spec.update(data_config_sha256=file_hash(data_config),evidence_limit="fixed selected speech sample; report speaker coverage and scorer explicitly")
        spec["generation_max_tokens"]=supplied.get("generation_max_tokens",128)
        dataset_file=supplied["dataset_file"]
        if set(spec["evaluation_indices"]) & {i for group in spec["calibration_indices"].values() for i in group}:
            raise ValueError("Speech calibration/evaluation indices overlap")
    path = out / "spec.json"
    if path.exists() and json.loads(path.read_text()) != spec:
        raise ValueError("Run specification changed")
    write_json(path, spec)
    print("Loading local pretrained Whisper tiny and pinned real-speech fixture", flush=True)
    processor = WhisperProcessor.from_pretrained(MODEL, revision=REVISION)
    processor.tokenizer.set_prefix_tokens(language="english", task="transcribe", predict_timestamps=False)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL, revision=REVISION,
        dtype=torch.float32, attn_implementation="eager").to(device).eval()
    data_path = hf_hub_download(spec["dataset"], dataset_file, repo_type="dataset", revision=spec["data_revision"])
    if data_config and file_hash(data_path)!=supplied["dataset_sha256"]:
        raise ValueError("Speech data bytes differ from supplied manifest")
    table = pq.read_table(data_path).to_pylist()
    samples = {}
    with torch.inference_mode():
        chosen=sorted(set(spec["evaluation_indices"]) | {i for group in spec["calibration_indices"].values() for i in group})
        for i in chosen:
            item = table[i]
            audio, rate = sf.read(io.BytesIO(item["audio"]["bytes"]), dtype="float32")
            if rate != 16000:
                raise ValueError("Expected actual 16 kHz recordings")
            features = processor.feature_extractor(audio, sampling_rate=rate, return_tensors="pt").input_features
            audio_truncated=len(audio)>processor.feature_extractor.n_samples
            if data_config and supplied.get("require_no_audio_truncation",False) and audio_truncated:
                raise ValueError("Selected speech exceeds encoder input limit")
            encoded = model.model.encoder(features.to(device)).last_hidden_state
            ids = torch.tensor(processor.tokenizer(item["text"]).input_ids)
            samples[i] = {"id": str(item["id"]), "text": item["text"], "ids": ids, "encoded": encoded,
                          "duration_seconds": len(audio)/rate,"audio_input_truncated":audio_truncated,
                          "speaker":str(item.get("speaker_id",str(item["id"]).split("-")[0]))}
    calibration = {int(seed): [samples[i] for i in idx] for seed, idx in spec["calibration_indices"].items()}
    evaluation = [samples[i] for i in spec["evaluation_indices"]]
    if data_config and supplied.get("require_disjoint_speakers",False):
        if {s["speaker"] for group in calibration.values() for s in group} & {s["speaker"] for s in evaluation}:
            raise ValueError("Speech calibration/evaluation speakers overlap")
    write_json(out / "manifest.json", {"spec": spec, "environment": environment(), "dataset_sha256": file_hash(data_path),
        "sample_ids": {str(i): {k: s[k] for k in ("id", "duration_seconds", "speaker", "audio_input_truncated")} for i, s in samples.items()},
        "cache_scope":"persistent cache after teacher transcript prefill; excludes weights/workspaces and generation peak",
        "generation": f"fixed English/transcribe/no-timestamps prefix; greedy; stock suppression lists; {spec['generation_max_tokens']}-token cap",
        "wer_normalization": "lowercase alphanumeric/apostrophe words; corpus word-edit sum / reference-word sum"})
    def measure(name, lm, ranks=None):
        path = out / "metrics" / f"{name}.json"
        if path.exists():
            return json.loads(path.read_text())
        print("Audio evaluation: " + name, flush=True)
        start = time.perf_counter()
        result = score(lm, evaluation, processor, model.generation_config,max_tokens=spec["generation_max_tokens"])
        result.update(seconds=time.perf_counter()-start, ranks=ranks)
        if ranks:
            for row, sample in zip(result["per_example"], evaluation):
                expected = sample["ids"].numel()*4*sum(ranks.values())
                if row["self_attention_bytes"] != expected:
                    raise AssertionError("Self-attention payload mismatch")
        write_json(path, result)
        return result
    native = CachedWhisper(model)
    results = {"uncompressed": measure("uncompressed", native)}
    factors = {i: {u: factorize(getattr(l.self_attn, u+"_proj").weight) for u in ("k", "v")}
               for i, l in enumerate(model.model.decoder.layers)}
    if device.type=="cuda":
        from compression.svd import factor_hash
        factor_dir=Path("factors/research/gpu")/out.name
        factor_dir.mkdir(parents=True,exist_ok=True)
        paths=[]
        for i,units in factors.items():
            for unit,triple in units.items():
                path=factor_dir/f"L{i:02d}_{unit}.pt"
                torch.save(dict(zip(("U","S","Vh"),triple)),path)
                paths.append(path)
        digest,hashes=factor_hash(paths)
        write_json(out/"factor_provenance.json",{"factor_directory":str(factor_dir),"factor_hash":digest,"file_hashes":hashes})
    candidates = {f"L{i:02d}_{u}": [int(len(t[1])*f) for f in spec["rank_fractions"]]
                  for i, kv in factors.items() for u, t in kv.items()}
    spectra = {f"L{i:02d}_{u}": t[1].tolist() for i, kv in factors.items() for u, t in kv.items()}
    write_json(out / "spectra.json", spectra)
    lm = WhisperSelfLatentLM(model, factors)
    full = {u: max(g) for u, g in candidates.items()}
    try:
        results["full_rank"] = measure("full_rank", lm, full)
        difference = abs(results["full_rank"]["mean_nll"]-results["uncompressed"]["mean_nll"])
        write_json(out / "verification.json", {"full_rank_abs_delta_nll": difference, "tolerance": 1e-4, "passed": difference < 1e-4})
        if difference >= 1e-4:
            raise AssertionError("Pretrained speech full-rank verification failed")
        energy = energy_options(spectra, candidates, 4)
        for fraction in spec["budgets"]:
            uniform = uniform_ranks(candidates, fraction)
            target = 4*sum(uniform.values())
            for method, ranks in (("uniform", uniform), ("energy", allocate(energy, target, exact=True).ranks)):
                lm.set_ranks(ranks)
                results[f"{method}_b{round(fraction*100)}"] = measure(f"{method}_b{round(fraction*100)}", lm, ranks)
        for seed, selected in calibration.items():
            path = out / f"sensitivity_seed{seed}.json"
            saved = json.loads(path.read_text()) if path.exists() else {"units": {}}
            if "baseline" not in saved:
                lm.set_ranks(full)
                saved["baseline"] = score(lm, selected, processor, model.generation_config, False)["mean_nll"]
            for u in sorted(candidates):
                row = saved["units"].setdefault(u, {})
                for rank in candidates[u]:
                    if str(rank) not in row:
                        trial = dict(full)
                        trial[u] = rank
                        lm.set_ranks(trial)
                        loss = saved["baseline"] if rank == full[u] else score(lm, selected, processor, model.generation_config, False)["mean_nll"]
                        row[str(rank)] = loss-saved["baseline"]
                        write_json(path, saved)
            options = {u: [RankOption(r, 4*r, saved["units"][u][str(r)]) for r in grid] for u, grid in candidates.items()}
            for fraction in spec["budgets"]:
                target = 4*sum(uniform_ranks(candidates, fraction).values())
                ranks = allocate(options, target, exact=True).ranks
                lm.set_ranks(ranks)
                name = f"loss_b{round(fraction*100)}_seed{seed}"
                results[name] = measure(name, lm, ranks)
    finally:
        lm.close()
    write_json(out / "results.json", results)
    write_json(out / "completion.json", {"status": f"completed_{device.type}_speech_study", "full_protocol_complete": False,"device":str(device)})
    print("Audio pilot complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/research/audio-whisper-tiny")
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--data-config")
    args=parser.parse_args()
    run(args.output,args.device,args.data_config)
