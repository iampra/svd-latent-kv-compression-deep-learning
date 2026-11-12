# evaluation

Owner: Member 3. Cache-aware NLL, perplexity, PIQA and ARC-Easy scoring (task O2), and memory accounting (task O3).

## Model interface (`lm.py`)

The evaluator only uses this interface; `opt/lm.py` implements it on the latent cache:

```python
class CachedLM:
    device: torch.device
    def reset(self) -> None                      # drop history; next step starts at position 0
    def step(self, input_ids[1, T]) -> logits    # [1, T, vocab]; appends T tokens to the cache
    def cache_bytes(self) -> int                 # persistent K/V storage only
```

`step` must accept **any T after any amount of history**. For every new token, it must use the right absolute position and causal masking over all cached tokens. `HFCachedLM` is the uncompressed reference implementation.

## Entry points

```python
from evaluation import nll, tasks, memory
nll.mean_nll(lm, seqs)             # calibration/sensitivity: total_nll, n_tokens, mean_nll, per_sequence
nll.perplexity(lm, windows)        # WikiText-2: exp(total loss / scored tokens)
tasks.piqa(lm, tok, examples)      # acc, acc_norm, per_example
tasks.arc_easy(lm, tok, examples)
memory.reconcile(lm, ranks, n_tokens, bytes_per_element)   # measured vs nominal latent bytes
memory.find_full_history(model, n_tokens, kv_width)       # retained full K/V detector
```

- **Chunked feeding:** sequences go through `step` in chunks (`chunk_size`, default 128), so every chunk after the first reads its history from the cache. Results do not depend on chunk size; the tests check 1, 7, 16 and 64.
- **Tasks:** prompts follow lm-evaluation-harness (`"Question: …\nAnswer:"` + `" <choice>"`). Only answer tokens are scored. `acc_norm` divides by the answer's character length. The cache is reset before each candidate.
- **Memory:** latent cache, factors, weights and peak runtime memory are reported separately.
- **Sanity check, uncompressed `facebook/opt-125m`:**
  - WikiText-2 perplexity is 31.76 with 1024-token windows. The published 27.65 is at 2048 context.
  - PIQA accuracy is 0.66 and ARC-Easy is 0.43, both on the first 300 examples. lm-eval reports 0.63 and 0.44.

## Tests

`python -m pytest tests/evaluation`. They run on CPU with a randomly initialised tiny OPT and need no downloads.
