# Presentation figures

Figures for the deck *KV_Compression_Research_NCState_Final*, mapped to its slide numbers. Every number on the results slides (13–17) was checked against the result files and matches.

- `figures/`: every image, ready to insert (PNG, 200 dpi)
- `numbers.md`: every plotted value (perplexity, PIQA, ARC-Easy for all four models, budgets and seeds)
- `make_figures.py`: regenerates the four-model figures (`python presentation/make_figures.py`)

Colours are the same in every figure: **blue = uniform, orange = energy, green = loss-aware, grey = native**.

## Where each figure goes

| Slide | Figure | What to say |
|---|---|---|
| 6 · Energy reads weights | `opt-1p3b_spectra.png` | K concentrates its energy in a few singular values; V is flatter. This is all energy allocation sees. |
| 10 · How loss-aware is chosen | `opt-1p3b_sensitivity.png` | Step 2, "Probe": loss damage from truncating one unit at a time. Early-layer K is nearly free to cut; V in layers 2–3 is fragile. |
| 13 · At 50%, loss wins | `ppl_ratio_vs_budget_4models.png` | All four models and all three budgets in one view. Green is lowest at 75% and 50% in every model. |
| 14 · At 50%: quality by model (replaces the text bars) | `ppl_bars_50pct_4models.png` | 12/12 loss-aware seeds beat energy; none reach native. Qwen: energy 3,096 vs loss 61–64. |
| **New, after 14** · 75% budget | `ppl_bars_75pct_4models.png` | Loss-aware also wins at 75%, 12/12 seeds; on OPT it is within 0.15 PPL of native. Qwen: uniform 673, energy 39, loss 18. |
| 16 · At 25% (replaces the text bars) | `ppl_bars_25pct_4models.png` | Energy wins on OPT-125M and OPT-2.7B; loss wins on OPT-1.3B and Qwen, but Qwen has collapsed under every method (>80× native). |
| 15 or 16 · Reversal | `opt_1p3b_vs_2p7b_ppl_ratio.png` | Optional zoom: the 2.7B loss-aware line jumps at 25% while energy stays lower. |
| 17 · Downstream accuracy | `accuracy_change_50pct_4models.png` | Replaces or sits beside the table. OPT moves by under 4 points; Qwen loses 9–35 points. Loss-aware loses least, except OPT-125M ARC-Easy, where all methods are within 0.3 points. |
| 18 · Interpreting the pattern | `opt-1p3b_allocation.png` | The mechanism: loss-aware cuts early-layer K hard and gives V about 60% of the budget; energy spreads rank more evenly. |
| Backup / Q&A | `opt-1p3b_quality.png`, `opt-2p7b_*.png` | Per-model detail with seed ranges, if someone asks. |

## Text changes the figures imply

1. **Slides 15, 16, 18, 22: add Qwen at 25%.** Its run used the same 25/50/75 grid. Energy scores 4,243 and loss-aware 1,197–1,364, so the count is **energy wins in 2 of 4 models at 25%**, not "2 of 3 OPT models". Note that Qwen is unusable at 25% under every method.
2. **Add the 75% result** (new slide above, or a column on slide 13). Loss-aware beats energy in all 12 seed runs there too, so the headline becomes: *loss-aware wins at 75% and 50% in every model; the ranking flips only at 25%*.
3. **Show uniform.** Slide 9 introduces it but no results slide uses it. Every new figure includes it.
4. **Slide 17: add OPT-125M and OPT-2.7B rows** (values in `numbers.md`). Reword "do not reliably recover native ability" to *"OPT stays within about 1 point of native (OPT-1.3B PIQA even exceeds it); Qwen loses 9–20 points"*.
5. **Slide 12: add the numbers.**
   - Full-rank vs. native perplexity: 31.761 / 31.761, 16.802 / 16.803, 14.326 / 14.325, 14.651 / 14.651.
   - Measured cache bytes equal planned bytes in every condition.

## Do not use

- `results/qwen25/qwen25_final_comparison.png` and the other `qwen25_*` figures: these come from an earlier Qwen 1.5B/3B run that compared only uniform and energy and scored a single prompt, not WikiText-2. They would contradict the 0.5B numbers.
- `results/research/analysis/*` (Qwen2.5-Math, DeepSeek distill, Whisper, SmolVLM2): different models from the four in this deck.

## Sources

| Model | Result files |
|---|---|
| OPT-125M | `results/opt/opt125-full-cpu/summary.csv` (on `main`) |
| OPT-1.3B | `results/opt/opt-1p3b/summary.csv` |
| OPT-2.7B | `results/opt/opt-2p7b/summary.csv` |
| Qwen2.5-0.5B | `results/research/gpu/full_qwen05/metrics/*.json` (on `main`) |
