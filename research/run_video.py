"""Natural video-fixture output-preservation pilot; not a video-QA benchmark."""

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoProcessor, DynamicCache, SmolVLMForConditionalGeneration
from transformers.video_utils import read_video_pyav
from transformers.utils import logging as hf_logging

from adapters.latent_lm import DecoderView, LatentLM
from allocation import RankOption, allocate, energy_options, uniform_ranks
from research.common import environment, file_hash, write_json
from research.verification import difference
from runner.environment import load_hf_token
from runner.llama import factorize_model

MODEL = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
REVISION = "7b375e1b73b11138ff12fe22c8f2822d8fe03467"
DATASET = "hf-internal-testing/fixtures_videos"
DATA_REVISION = "e975b1ee56569c79c512e86560b8dab6812d6739"
CLIPS = ["archery.mp4", "Big_Buck_Bunny_720_10s_10MB.mp4", "sample_demo_1.mp4", "tiny_video.mp4"]
QUESTION = "Describe this video in one sentence."


class EmbeddedNativeLM:
    def __init__(self, model):
        self.model = model
        self.device=next(model.parameters()).device
        self.reset()

    def reset(self):
        self.cache = DynamicCache(config=self.model.config)

    @torch.inference_mode()
    def step(self, ids):
        return self.model(input_ids=ids.to(self.device), past_key_values=self.cache, use_cache=True).logits

    @torch.inference_mode()
    def step_embeds(self, embeds):
        return self.model(inputs_embeds=embeds, past_key_values=self.cache, use_cache=True).logits

    def cache_bytes(self):
        return sum(t.numel()*t.element_size() for layer in self.cache.layers
                   for t in (layer.keys, layer.values) if t is not None)


@torch.inference_mode()
def reference_caption(lm, embeds, eos_id, limit=16):
    lm.reset()
    logits = lm.step_embeds(embeds)[0, -1]
    generated = []
    for _ in range(limit):
        token = int(logits.argmax())
        if token == eos_id and generated:
            break
        generated.append(token)
        logits = lm.step(torch.tensor([[token]]))[0, -1]
    return generated


@torch.inference_mode()
def answer_logits(lm, sample):
    lm.reset()
    logits = lm.step_embeds(sample["embeddings"])
    p = sample["prompt_length"]
    return logits[0, p-1:p-1+len(sample["answer_ids"])]


def score(lm, examples):
    rows = []
    for sample in examples:
        logits = answer_logits(lm, sample).float()
        nll = float(F.cross_entropy(logits, torch.tensor(sample["answer_ids"],device=logits.device)))
        logp = logits.log_softmax(-1)
        kl = float((sample["teacher_prob"]*(sample["teacher_logp"]-logp)).sum(-1).mean())
        rows.append({"clip": sample["clip"], "nll": nll, "teacher_kl_raw": kl,
                     "teacher_kl": max(0.0, kl), "targets": len(sample["answer_ids"]),
                     "tokens_cached": sample["embeddings"].shape[1], "cache_bytes": lm.cache_bytes()})
        lm.reset()
    return {"mean_nll": sum(r["nll"] for r in rows)/len(rows),
            "mean_teacher_kl": sum(r["teacher_kl"] for r in rows)/len(rows), "per_clip": rows}


def run(output, device="cpu", length_matched_text=False):
    device=torch.device(device)
    if device.type=="cuda":
        from research.cuda_runtime import require_cuda
        device=require_cuda()
    load_hf_token()
    hf_logging.disable_progress_bar()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    spec = {"model": MODEL, "revision": REVISION, "dataset": DATASET, "data_revision": DATA_REVISION,
        "calibration_clips": CLIPS[:1], "evaluation_clips": CLIPS[1:], "frames": 2,
        "frame_selection": "uniform endpoints decoded explicitly with PyAV; real timestamps",
        "caption_limit": 16, "rank_fractions": [0.25, 0.5, 1.0], "budget": 0.5,
        "calibration_modes": ["text_only_same_question_and_teacher_caption", "matched_video"],
        "target": "preserve uncompressed model captions/distributions, not true video-QA accuracy",
        "limitations": ["one calibration clip", "three fixed held-out test fixtures", "no human ground truth", "possible shared source footage", "short generated references"]}
    if device.type=="cuda":
        spec["device"]=str(device)
    if length_matched_text:
        spec["calibration_modes"].append("text_repeated_tokens_matched_to_visual_prompt_length")
        spec["limitations"].append("repeated text controls length, not natural text semantics or information")
    path = out / "spec.json"
    if path.exists() and json.loads(path.read_text()) != spec:
        raise ValueError("Video run specification changed")
    write_json(path, spec)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    model = SmolVLMForConditionalGeneration.from_pretrained(MODEL, revision=REVISION,
        dtype=torch.float32, attn_implementation="eager").to(device).eval()
    view = DecoderView(model.model.text_model, model.lm_head).eval()
    native = EmbeddedNativeLM(view)
    prepared, provenance = [], []
    provenance_path = hf_hub_download(DATASET, "provenance.jsonl", repo_type="dataset", revision=DATA_REVISION)
    licensing = {r["path"]: r for r in map(json.loads, Path(provenance_path).read_text().splitlines())}
    with torch.inference_mode():
        for clip in CLIPS:
            print("Preparing actual video: " + clip, flush=True)
            if licensing[clip]["verdict"] != "GREEN":
                raise ValueError("Fixture provenance requires unresolved rights review")
            file = hf_hub_download(DATASET, clip, repo_type="dataset", revision=DATA_REVISION)
            if file_hash(file) != licensing[clip]["sha256"]:
                raise ValueError("Video bytes differ from provenance record")
            video, meta = read_video_pyav(file, lambda metadata: np.linspace(0, metadata.total_num_frames-1, 2, dtype=int))
            messages = [{"role": "user", "content": [{"type": "video", "video": video}, {"type": "text", "text": QUESTION}]}]
            inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt", do_sample_frames=False, video_metadata=[[meta]])
            inputs={key:value.to(device) if isinstance(value,torch.Tensor) else value for key,value in inputs.items()}
            original = model(**inputs, use_cache=False)
            embeddings = model.model.inputs_merger(inputs["input_ids"], model.get_input_embeddings()(inputs["input_ids"]), original.image_hidden_states)
            bridge_logits = view(inputs_embeds=embeddings, use_cache=False).logits
            error = difference(bridge_logits, original.logits)
            if error["max_abs"] > 1e-5:
                raise AssertionError("Multimodal-to-decoder bridge mismatch")
            answer = reference_caption(native, embeddings, processor.tokenizer.eos_token_id)
            sample = {"clip": clip, "prompt_length": embeddings.shape[1], "answer_ids": answer,
                      "embeddings": torch.cat([embeddings, model.get_input_embeddings()(torch.tensor([answer],device=device))], 1)}
            logits = answer_logits(native, sample)
            sample["teacher_logp"] = logits.float().log_softmax(-1)
            sample["teacher_prob"] = sample["teacher_logp"].exp()
            prepared.append(sample)
            provenance.append({"clip": clip, "sha256": file_hash(file), "licensing": licensing[clip],
                "frame_indices": list(map(int, meta.frames_indices)), "fps": meta.fps,
                "timestamps": meta.timestamps, "pixel_shape": list(inputs["pixel_values"].shape),
                "prompt_tokens": embeddings.shape[1], "prepared_embedding_bytes": sample["embeddings"].numel()*4,
                "projected_vision_feature_bytes": original.image_hidden_states.numel()*4,
                "bridge_error": error, "teacher_caption": processor.tokenizer.decode(answer, skip_special_tokens=True)})
            print("Reference prepared; not a human ground truth: " + provenance[-1]["teacher_caption"], flush=True)
        cal = prepared[0]
        text_messages = [{"role": "user", "content": [{"type": "text", "text": QUESTION}]}]
        text_ids = processor.apply_chat_template(text_messages, add_generation_prompt=True, tokenize=True, return_tensors="pt")
        if isinstance(text_ids, list):
            text_ids = torch.tensor([text_ids])
        text_ids=text_ids.to(device)
        text_embeddings = model.get_input_embeddings()(text_ids)
        text_cal = {"clip": "text-only-calibration:"+cal["clip"], "prompt_length": text_embeddings.shape[1],
                    "answer_ids": cal["answer_ids"], "teacher_logp": cal["teacher_logp"], "teacher_prob": cal["teacher_prob"],
                    "embeddings": torch.cat([text_embeddings, model.get_input_embeddings()(torch.tensor([cal["answer_ids"]],device=device))], 1)}
        if length_matched_text:
            length=cal["prompt_length"]
            repeated=text_ids.repeat(1,(length+text_ids.shape[1]-1)//text_ids.shape[1])[:,:length]
            matched={**text_cal,"clip":"length-matched-text:"+cal["clip"],"prompt_length":length,
                "embeddings":torch.cat([model.get_input_embeddings()(repeated),
                    model.get_input_embeddings()(torch.tensor([cal["answer_ids"]],device=device))],1)}
            write_json(out/"calibration_control.json",{"video_prompt_tokens":cal["prompt_length"],
                "matched_text_prompt_tokens":matched["prompt_length"],"short_text_prompt_tokens":text_cal["prompt_length"],
                "construction":"repeat text-only template token IDs and truncate to visual prompt length; same caption target",
                "limitation":"length matched; semantics and information content are not matched"})
    write_json(out / "manifest.json", {"spec": spec, "environment": environment(), "clips": provenance,
        "preprocessing_note": "installed fast processor uses BICUBIC when LANCZOS tensor resizing is unavailable; same inputs reused across all conditions",
        "memory_note": "projected visual features/prepared embeddings and model weights are separate from decoder KV; only KV reduction is tested"})
    # Retain only the original decoder and precomputed embeddings for the sweep.
    del model, original, inputs, video
    gc.collect()
    evaluation = prepared[1:]
    results = {"uncompressed": score(native, evaluation)}
    factors, factor_paths = factorize_model(view,Path("factors/research/gpu")/out.name if device.type=="cuda" else None)
    if factor_paths:
        from compression.svd import factor_hash
        digest,hashes=factor_hash(factor_paths)
        write_json(out/"factor_provenance.json",{"factor_hash":digest,"file_hashes":hashes,
            "factor_directory":str(Path("factors/research/gpu")/out.name)})
    spectra = {f"L{i:02d}_{u}": t[1].tolist() for i, kv in factors.items() for u, t in kv.items()}
    candidates = {u: [int(len(s)*f) for f in spec["rank_fractions"]] for u, s in spectra.items()}
    write_json(out / "spectra.json", spectra)
    full = {u: max(grid) for u, grid in candidates.items()}
    lm = LatentLM(view, factors)
    try:
        full_score = score(lm, evaluation)
        delta = abs(full_score["mean_nll"]-results["uncompressed"]["mean_nll"])
        write_json(out / "verification.json", {"full_rank_abs_delta_nll": delta, "tolerance": 1e-4, "passed": delta < 1e-4})
        if delta >= 1e-4:
            raise AssertionError("Video-conditioned full-rank parity failed")
        results["full_rank"] = full_score
        uniform = uniform_ranks(candidates, 0.5)
        target = 4*sum(uniform.values())
        energy = allocate(energy_options(spectra, candidates, 4), target, exact=True).ranks
        for name, ranks in (("uniform", uniform), ("energy", energy)):
            lm.set_ranks(ranks)
            results[name] = {**score(lm, evaluation), "ranks": ranks}
            write_json(out / "results_partial.json", results)
        modes=[("text_only",[text_cal]),("video",[cal])]
        if length_matched_text:
            modes.append(("text_length_matched",[matched]))
        for mode, calibration in modes:
            path = out / f"sensitivity_{mode}.json"
            saved = json.loads(path.read_text()) if path.exists() else {"units": {}}
            if "baseline" not in saved:
                lm.set_ranks(full)
                saved["baseline"] = score(lm, calibration)["mean_nll"]
            for u in sorted(candidates):
                row = saved["units"].setdefault(u, {})
                for rank in candidates[u]:
                    if str(rank) in row:
                        continue
                    trial = dict(full)
                    trial[u] = rank
                    lm.set_ranks(trial)
                    loss = saved["baseline"] if rank == full[u] else score(lm, calibration)["mean_nll"]
                    row[str(rank)] = loss-saved["baseline"]
                    write_json(path, saved)
                    print(f"Video sensitivity {mode} {u} r{rank}: {loss-saved['baseline']:+.5f}", flush=True)
            options = {u: [RankOption(r, r*4, saved["units"][u][str(r)]) for r in grid] for u, grid in candidates.items()}
            ranks = allocate(options, target, exact=True).ranks
            lm.set_ranks(ranks)
            results["loss_"+mode] = {**score(lm, evaluation), "ranks": ranks}
        for name, result in results.items():
            if name in {"uncompressed", "full_rank"}:
                continue
            for row in result["per_clip"]:
                if row["cache_bytes"] != row["tokens_cached"]*target:
                    raise AssertionError("Multimodal KV bytes do not match the common target")
        write_json(out / "results.json", results)
    finally:
        lm.close()
    write_json(out / "completion.json", {"status": "completed_video_preservation_pilot", "video_qa_accuracy_measured": False})
    print("Video preservation pilot complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/research/video-smolvlm2")
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--length-matched-text",action="store_true")
    args=parser.parse_args()
    run(args.output,args.device,args.length_matched_text)
