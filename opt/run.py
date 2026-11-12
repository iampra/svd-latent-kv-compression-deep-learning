"""End-to-end OPT experiment: the per-model protocol, steps 1-8.

    python -m opt.run --config configs/opt/opt-1p3b.json                 # all stages
    python -m opt.run --config configs/opt/opt-1p3b.json --stages verify  # one stage

Stages are resumable: finished outputs are reused, so a rerun picks up where it stopped.
Outputs go to results/<tag>/ (small, committed) and factors/<tag>/ (large, gitignored).
"""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import load
from data.build_manifests import MANIFEST_DIR
from data.sources import DATA_PROTOCOL_VERSION
from evaluation import memory, nll, tasks
from evaluation.lm import HFCachedLM
from opt import allocation, sensitivity, svd
from opt.lm import OPTLatentLM, full_ranks

ROOT = Path(__file__).resolve().parents[1]
STAGES = ["manifest", "factors", "verify", "sensitivity", "allocate", "evaluate", "summary"]
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def read_json(path):
    return json.loads(path.read_text())


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Experiment:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.out = ROOT / cfg["results_dir"]
        self.factor_dir = ROOT / cfg["factors_dir"]
        self.device = torch.device(device)
        self.dtype = DTYPES[cfg["dtype"]]
        self.bpe = torch.finfo(self.dtype).bits // 8
        log(f"loading {cfg['model_id']}@{cfg['revision'][:8]} as {cfg['dtype']} on {self.device}")
        self.tok = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"])
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg["model_id"], revision=cfg["revision"], dtype=self.dtype).to(self.device).eval()
        mc = self.model.config
        self.n_layers, self.kv_width = mc.num_hidden_layers, mc.hidden_size
        self._factors = self._latent = None

    # ---- shared pieces -------------------------------------------------------------
    @property
    def factors(self):
        if self._factors is None:
            self.stage_factors()
        return self._factors

    @property
    def grids(self):
        return svd.rank_grids(self.factors)

    def latent(self, ranks):
        if self._latent is None:
            self._latent = OPTLatentLM(self.model, self.factors, ranks)
        self._latent.set_ranks(ranks)
        return self._latent

    def reference(self):
        if self._latent is not None:
            self._latent.uninstall()
            self._latent = None
        return HFCachedLM(self.model)

    # ---- step 1: manifest ----------------------------------------------------------
    def stage_manifest(self):
        cfg, mc = self.cfg, self.model.config
        unique = {p.data_ptr(): p.numel() for p in self.model.parameters()}
        dev = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else platform.processor()
        write_json(self.out / "manifest.json", {
            "family": "opt", "tag": cfg["tag"], "model_id": cfg["model_id"], "revision": cfg["revision"],
            "tokenizer_revision": cfg["revision"], "param_count": sum(unique.values()),
            "config": {k: getattr(mc, k) for k in ("num_hidden_layers", "hidden_size", "num_attention_heads",
                                                    "ffn_dim", "max_position_embeddings", "enable_bias",
                                                    "do_layer_norm_before")},
            "attention": "multi-head (n_kv_heads == n_heads), learned positional embeddings (offset 2), no RoPE",
            "runtime_dtype": cfg["dtype"], "svd_dtype": "float32", "device": str(self.device), "device_name": dev,
            "software": {"python": sys.version.split()[0], "torch": torch.__version__,
                         "transformers": transformers.__version__, "platform": platform.platform()},
            "code_commit": git("rev-parse", "HEAD"), "code_dirty": bool(git("status", "--porcelain")),
            "data_protocol": DATA_PROTOCOL_VERSION,
            "data_manifest_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in sorted(MANIFEST_DIR.glob("*.json"))},
            "settings": {k: cfg[k] for k in ("budgets", "seeds", "seq_len", "n_calibration", "calib_chunk",
                                             "eval_chunk", "max_windows", "max_task_examples", "smoke")},
            "batch_size": 1,
        })
        log(f"manifest: {sum(unique.values()):,} unique parameters")

    # ---- step 3: factors -----------------------------------------------------------
    def stage_factors(self):
        meta_path = self.out / "factors.json"
        if meta_path.exists() and (self.factor_dir / f"layer{self.n_layers - 1:02d}.pt").exists():
            meta = read_json(meta_path)
            self._factors = svd.load_factors(self.factor_dir, self.n_layers)
            if svd.factor_hash(self._factors) != meta["factor_hash"]:
                raise ValueError(f"factor hash mismatch in {self.factor_dir}")
            return
        log("computing FP32 SVD of every k_proj / v_proj")
        t0 = time.time()
        self._factors = svd.factorize_model(self.model)
        seconds = time.time() - t0
        h = svd.save_factors(self._factors, self.factor_dir)
        with open(self.out / "spectra.csv", "w", newline="") as f:
            w = csv.DictWriter(f, ["layer", "unit", "index", "sigma"])
            w.writeheader()
            w.writerows(svd.spectra_rows(self._factors))
        write_json(meta_path, {"factor_hash": h, "factors_dir": self.cfg["factors_dir"], "svd_seconds": seconds,
                               "shapes": {u: [list(t.shape) for t in self._factors[0][u]] for u in svd.UNITS},
                               "rank_grid": svd.rank_grids(self._factors)[0]})
        log(f"factors saved ({seconds:.1f}s), hash {h[:12]}")

    # ---- step 2: full-rank verification ---------------------------------------------
    def stage_verify(self):
        cfg = self.cfg
        dev = load.dev_sequences(self.tok, cfg["seq_len"])[:2]
        tol = 1e-4 if self.dtype == torch.float32 else 2e-2
        rec = {"dtype": cfg["dtype"], "nll_tolerance": tol}

        ref_lm = self.reference()
        with torch.no_grad():
            ids96 = dev[0, :96][None].to(self.device)
            ref_logits = self.model(input_ids=ids96).logits[0].float()
        ref_nll = nll.mean_nll(ref_lm, dev, cfg["seq_len"])["mean_nll"]
        before = ref_logits.clone()

        lm = self.latent(full_ranks(self.grids))
        lat_nll = nll.mean_nll(lm, dev, cfg["eval_chunk"])["mean_nll"]
        rec["full_rank_nll"] = {"stock": ref_nll, "latent_chunked": lat_nll, "abs_diff": abs(lat_nll - ref_nll)}

        lm.reset()
        parts = [lm.step(ids96[:, :64])[0]] + [lm.step(ids96[:, t:t + 1])[0] for t in range(64, 96)]
        dec = torch.cat(parts).float()
        rec["prefill64_decode32_vs_stock"] = {
            "max_abs_logit_diff": (dec - ref_logits).abs().max().item(),
            "rel_logit_diff": ((dec - ref_logits).norm() / ref_logits.norm()).item(),
            "argmax_agreement": (dec.argmax(-1) == ref_logits.argmax(-1)).float().mean().item()}

        a = nll.token_logprobs(lm, dev[1], cfg["eval_chunk"])
        lm.step(dev[0, :100][None])
        b = nll.token_logprobs(lm, dev[1], cfg["eval_chunk"])
        rec["reset_max_abs_diff"] = (a - b).abs().max().item()

        attn = self.model.model.decoder.layers[0].self_attn.orig
        rec["bias_norms_layer0"] = {u: getattr(attn, f"{u}_proj").bias.float().norm().item() for u in svd.UNITS}

        half = allocation.allocate("uniform", self.grids, 0.5, allocation.uniform_objective(self.grids, 0.5))
        lm = self.latent(half["ranks"])
        half_nll = nll.mean_nll(lm, dev, cfg["eval_chunk"])["mean_nll"]
        lm.reset()
        lm.step(dev[0][None])
        rec["uniform50"] = {
            "nll": half_nll, "nll_increase": half_nll - lat_nll,
            **memory.reconcile(lm, half["ranks"], cfg["seq_len"], self.bpe),
            "full_cache_bytes": memory.full_cache_bytes(self.n_layers, self.kv_width, cfg["seq_len"], self.bpe),
            "full_history_tensors": [list(s) for s in memory.find_full_history(
                self.model, cfg["seq_len"], self.kv_width, exclude=lm.cache.k + lm.cache.v)]}
        lm.reset()

        self.reference()
        with torch.no_grad():
            after = self.model(input_ids=ids96).logits[0].float()
        rec["restored_exactly"] = bool(torch.equal(after, before))

        rec["pass"] = {
            "full_rank_nll": rec["full_rank_nll"]["abs_diff"] < tol,
            "decode_argmax": rec["prefill64_decode32_vs_stock"]["argmax_agreement"] >= 0.97,
            "reset": rec["reset_max_abs_diff"] < 1e-3,
            "compression_in_path": rec["uniform50"]["nll_increase"] > 0,
            "bytes_reconciled": rec["uniform50"]["match"],
            "no_full_history": rec["uniform50"]["full_history_tensors"] == [],
            "restored": rec["restored_exactly"]}
        rec["all_pass"] = all(rec["pass"].values())
        write_json(self.out / "verification.json", rec)
        log(f"verification: {'PASS' if rec['all_pass'] else 'FAIL'} {rec['pass']}")
        if not rec["all_pass"]:
            raise SystemExit("verification failed; see verification.json")

    # ---- step 4: sensitivity -------------------------------------------------------
    def stage_sensitivity(self):
        cfg = self.cfg
        for seed in cfg["seeds"]:
            seqs = load.calibration_sequences(self.tok, seed, cfg["seq_len"])[:cfg["n_calibration"]]
            n_trials = sum(len(g[u]) - 1 for g in self.grids for u in svd.UNITS)
            log(f"sensitivity seed {seed}: {n_trials} trials x {len(seqs)} sequences")
            sensitivity.measure(self.latent(full_ranks(self.grids)), seqs, self.grids, seed,
                                self.out / f"sensitivity_seed{seed}.csv", cfg["calib_chunk"], log)

    # ---- step 5: allocations -------------------------------------------------------
    def conditions(self):
        out = []
        for b in self.cfg["budgets"]:
            tag = f"b{round(b * 100)}"
            out += [(f"uniform_{tag}", "uniform", b, None), (f"energy_{tag}", "energy", b, None)]
            out += [(f"loss_{tag}_seed{s}", "loss", b, s) for s in self.cfg["seeds"]]
        return out

    def stage_allocate(self):
        grids = self.grids
        svd_s = read_json(self.out / "factors.json")["svd_seconds"]
        for name, method, frac, seed in self.conditions():
            t0 = time.time()
            if method == "uniform":
                obj, extra = allocation.uniform_objective(grids, frac), 0.0
            elif method == "energy":
                obj, extra = allocation.energy_objective(self.factors, grids), svd_s
            else:
                rows = sensitivity.read_rows(self.out / f"sensitivity_seed{seed}.csv")
                obj, extra = allocation.loss_objective(rows, grids), svd_s + sum(r["seconds"] for r in rows)
            a = allocation.allocate(method, grids, frac, obj)
            a.update({"condition": name, "seed": seed, "solver_seconds": time.time() - t0,
                      "construction_seconds": time.time() - t0 + extra,
                      "cache_bytes_per_token": a["rank_sum"] * self.bpe,
                      "nominal_cache_bytes_at_seq_len": memory.nominal_cache_bytes(
                          a["ranks"], self.cfg["seq_len"], self.bpe)})
            write_json(self.out / "allocations" / f"{name}.json", a)
        log(f"allocations written for {len(self.conditions())} conditions")

    # ---- steps 6-7: evaluation ---------------------------------------------------------
    def evaluate_one(self, name, lm, ranks):
        cfg, seq = self.cfg, self.cfg["seq_len"]
        windows = load.wikitext2_windows(self.tok, seq, cfg["max_windows"])
        piqa_ex = load.piqa_examples(cfg["max_task_examples"])
        arc_ex = load.arc_easy_examples(cfg["max_task_examples"])
        t0 = time.time()
        _, peak = memory.peak_memory(lambda: nll.token_logprobs(lm, windows[0], cfg["eval_chunk"]), self.device)
        ppl = nll.perplexity(lm, windows, cfg["eval_chunk"])
        p = tasks.piqa(lm, self.tok, piqa_ex, cfg["eval_chunk"])
        a = tasks.arc_easy(lm, self.tok, arc_ex, cfg["eval_chunk"])
        lm.reset()
        lm.step(windows[0][None])
        latents = lm.cache.k + lm.cache.v if hasattr(lm, "cache") and hasattr(lm.cache, "k") else []
        mem = {**memory.reconcile(lm, ranks, seq, self.bpe),
               "full_cache_bytes": memory.full_cache_bytes(self.n_layers, self.kv_width, seq, self.bpe),
               "factor_bytes": memory.factor_bytes(self.factors, ranks, self.bpe) if latents else 0,
               "factor_bytes_interpretation": "legacy nominal prefix-trimmed basis size; not actual resident prepared bases",
               "prepared_basis_bytes": lm.prepared_basis_bytes() if latents else 0,
               "weight_bytes": memory.weight_bytes(self.model), "peak_allocated_bytes": peak,
               "full_history_tensors": len(memory.find_full_history(self.model, seq, self.kv_width,
                                                                    exclude=latents))}
        lm.reset()
        rec = {"condition": name, "ppl": ppl["ppl"], "mean_nll": ppl["mean_nll"], "n_tokens": ppl["n_tokens"],
               "n_windows": len(windows), "piqa": {k: p[k] for k in ("acc", "acc_norm", "n")},
               "arc_easy": {k: a[k] for k in ("acc", "acc_norm", "n")}, "memory": mem,
               "retained_frac": sum(r["k"] + r["v"] for r in ranks) / sum(r["k"] + r["v"] for r in
                                                                          full_ranks(self.grids)),
               "eval_seconds": time.time() - t0}
        d = self.out / "per_example"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"{name}.jsonl", "w") as f:
            for i, w in enumerate(ppl["per_sequence"]):
                f.write(json.dumps({"task": "wikitext2", "window": i, **w}) + "\n")
            for task, res in (("piqa", p), ("arc_easy", a)):
                for row in res["per_example"]:
                    f.write(json.dumps({"task": task, **row}) + "\n")
        return rec

    def stage_evaluate(self):
        full = full_ranks(self.grids)
        todo = [("uncompressed", None), ("full_rank", full)]
        todo += [(n, read_json(self.out / "allocations" / f"{n}.json")) for n, *_ in self.conditions()]
        for name, spec in todo:
            path = self.out / "metrics" / f"{name}.json"
            if path.exists():
                continue
            log(f"evaluating {name}")
            if name == "uncompressed":
                rec = self.evaluate_one(name, self.reference(), full)
                rec["memory"]["note"] = "stock HF cache; full_history_tensors > 0 is expected here"
            elif name == "full_rank":
                rec = self.evaluate_one(name, self.latent(full), full)
            else:
                rec = self.evaluate_one(name, self.latent(spec["ranks"]), spec["ranks"])
                rec.update({k: spec[k] for k in ("method", "budget_frac", "seed", "rank_sum", "rank_slack",
                                                  "construction_seconds")})
            write_json(path, rec)
            log(f"{name}: ppl {rec['ppl']:.3f} piqa {rec['piqa']['acc']:.3f} arc {rec['arc_easy']['acc']:.3f}")

    # ---- step 8: summary and energy-vs-loss comparison ---------------------------------
    def stage_summary(self):
        metrics = {p.stem: read_json(p) for p in sorted((self.out / "metrics").glob("*.json"))}
        rows = []
        for name, m in metrics.items():
            rows.append({"condition": name, "method": m.get("method", name), "budget_frac": m.get("budget_frac", 1.0),
                         "seed": m.get("seed"), "retained_frac": m["retained_frac"],
                         "cache_bytes": m["memory"]["measured_cache_bytes"], "bytes_match": m["memory"]["match"],
                         "ppl": m["ppl"], "piqa_acc": m["piqa"]["acc"], "piqa_acc_norm": m["piqa"]["acc_norm"],
                         "arc_acc": m["arc_easy"]["acc"], "arc_acc_norm": m["arc_easy"]["acc_norm"],
                         "construction_seconds": m.get("construction_seconds")})
        with open(self.out / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)

        grids, comps = self.grids, []
        for b in self.cfg["budgets"]:
            tag = f"b{round(b * 100)}"
            e_name = f"energy_{tag}"
            for s in self.cfg["seeds"]:
                l_name = f"loss_{tag}_seed{s}"
                if e_name not in metrics or l_name not in metrics:
                    continue
                ea = read_json(self.out / "allocations" / f"{e_name}.json")["ranks"]
                la = read_json(self.out / "allocations" / f"{l_name}.json")["ranks"]
                em, lmet = metrics[e_name], metrics[l_name]
                comps.append({
                    "budget_frac": b, "seed": s,
                    "layer_disagreement": sum(ea[i] != la[i] for i in range(len(ea))) / len(ea),
                    "unit_disagreement": sum(ea[i][u] != la[i][u] for i in range(len(ea)) for u in svd.UNITS)
                    / (2 * len(ea)),
                    "k_disagreement": sum(ea[i]["k"] != la[i]["k"] for i in range(len(ea))) / len(ea),
                    "v_disagreement": sum(ea[i]["v"] != la[i]["v"] for i in range(len(ea))) / len(ea),
                    "norm_rank_distance": sum(abs(ea[i][u] - la[i][u]) / grids[i][u][-1]
                                              for i in range(len(ea)) for u in svd.UNITS) / (2 * len(ea)),
                    "ppl_energy_minus_loss": em["ppl"] - lmet["ppl"],
                    "rel_ppl_increase": em["ppl"] / lmet["ppl"] - 1,
                    "piqa_loss_minus_energy_pp": 100 * (lmet["piqa"]["acc"] - em["piqa"]["acc"]),
                    "arc_loss_minus_energy_pp": 100 * (lmet["arc_easy"]["acc"] - em["arc_easy"]["acc"]),
                    "same_bytes": em["memory"]["measured_cache_bytes"] == lmet["memory"]["measured_cache_bytes"]})
        if comps:
            with open(self.out / "energy_vs_loss.csv", "w", newline="") as f:
                w = csv.DictWriter(f, list(comps[0]))
                w.writeheader()
                w.writerows(comps)
        log(f"summary: {len(rows)} conditions, {len(comps)} energy-vs-loss comparisons")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stages", nargs="+", default=["all"], choices=["all"] + STAGES)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    cfg = read_json(Path(args.config))
    exp = Experiment(cfg, args.device)
    exp.out.mkdir(parents=True, exist_ok=True)
    for stage in STAGES if "all" in args.stages else [s for s in STAGES if s in args.stages]:
        log(f"== {stage}")
        getattr(exp, f"stage_{stage}")()


if __name__ == "__main__":
    main()
