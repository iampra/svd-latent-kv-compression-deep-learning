# Claim/evidence self-review

AI-assisted self-review using the documented peer-review skill. No independent
reviewer, journal decision or human verification is implied. This review is
intended to make the working draft inspectable rather than certify publication.

| Review question | Finding/action | Remaining limitation |
|---|---|---|
| Was the hypothesis frozen before outcomes? | PLAN precedes new pretrained compression outcomes; imported results were already known. A1--A5 document computational/scope details. | This is version-controlled prospective planning, not external preregistration. A6 ablations are explicitly post hoc. |
| Are methods compared at equal actual bytes? | Exact-equality solver, fresh resets and payload assertions; measured counts retained. | Equal cache payload is not equal total or peak memory. Historical Qwen mixed dtypes require a separate audit. |
| Did numerical controls exclude implementation damage? | Native/full-rank/cached checks and adapter tests; initial DeepSeek failure retained with amended gate and native-chunk reference. | Bounded agreement on test inputs, not a proof for every prompt. Historical OPT/Qwen reduced-precision controls have larger drift. |
| Is there a competing baseline? | Uniform and unit-normalized energy use the same grid and evaluator within each new study. | No matched external Palu/activation-aware/quantization baseline; no state-of-the-art superiority claim. |
| Are null and negative findings preserved? | All seeds/budgets saved. Math 75% and speech 75% reversals remain; forced-minimum equality is labeled as a grid boundary. | Small samples can exaggerate differences. No universally successful allocation rule is established. |
| Are statistical units valid? | Text paired windows, seed ranges separately, descriptive within-rank correlations; no token-level p-values. | Windows can be dependent; speech has one speaker; video fixtures may share content. Conditional intervals are not population inference. |
| Is the parent/distill comparison causal? | Actual parent used and both parameter counts/configs recorded; comparisons focus on within-model compression deltas. | Tokenizer, embedding tying, maximum context and prompting differ. The training objective is not an isolated intervention. |
| Does text NLL prove reasoning ability? | Separate explicit-final generated probes and gold-prefix NLL, with cap/censoring saved. | Four questions and short greedy outputs are not a benchmark. Native baseline weakness/censoring can make preservation unidentifiable. |
| Does video teacher preservation prove understanding? | Both KL and teacher-caption-prefix NLL shown on held-out clips. | No human video-QA labels; only two frames; calibration input length/content confounded with modality. |
| Does speech generalize? | Actual audio/transcripts, word-edit totals and recognition outputs retained. | Tiny same-speaker fixture and custom normalization; not official LibriSpeech scoring or broad audio understanding. |
| Does targeted compression reduce deployment memory? | Self/cross/encoder costs split; derived factor overhead quantified; no speed claim. | Short-context retained factors can exceed cache savings; process peak and optimized static deployment remain unmeasured. |
| Can another person inspect all evidence? | Model/data revisions, example selection, actual outcomes, logs and hashes retained; Windows input snapshots and LF audit preserve provenance. | Speech/video original factor hashes unavailable; ignored model/factor caches must be regenerated for independent execution. |
| Are source and artifact checks human verification? | Inventory explicitly marks human verification false; primary-source literature links retained. | A person must verify references, outputs and interpretations before submission; no gate is fabricated as satisfied. |

Release/readiness decision: suitable as an **exploratory repository research
working draft**: all declared CPU runs completed and passed the arithmetic/hash
audit. Not
ready to claim universal improvement, lossless compression, lower end-to-end
memory/latency, causal distillation or modality effects, benchmark-level
reasoning/video accuracy, native-MLA support, or independent replication.

The remaining research and external dependencies are listed in EXPERIMENTS.md.
They are not routine code tasks that can truthfully be marked done from a small
CPU fixture study. No further publication action or outside messaging is taken.
