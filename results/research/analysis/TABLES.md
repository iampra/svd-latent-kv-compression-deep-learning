# Generated outcome tables

Regenerate with `python -m research.analyze`. Completed runs only.
No cross-tokenizer raw PPL comparison; no inferential significance claim.

| Study | Condition | NLL | Change vs native | Other outcome |
|---|---|---:|---:|---|
| math-parent-cpu | uncompressed | 3.77392 | +0.00000 |  |
| math-parent-cpu | full_rank | 3.77392 | +0.00000 |  |
| math-parent-cpu | uniform_b75 | 6.35060 | +2.57668 |  |
| math-parent-cpu | energy_b75 | 3.85978 | +0.08585 |  |
| math-parent-cpu | uniform_b50 | 9.09666 | +5.32274 |  |
| math-parent-cpu | energy_b50 | 9.26181 | +5.48789 |  |
| math-parent-cpu | uniform_b25 | 10.34060 | +6.56668 |  |
| math-parent-cpu | energy_b25 | 10.34060 | +6.56668 |  |
| math-parent-cpu | loss_b75_seed0 | 3.99975 | +0.22583 |  |
| math-parent-cpu | loss_b50_seed0 | 4.50977 | +0.73585 |  |
| math-parent-cpu | loss_b25_seed0 | 10.34060 | +6.56668 |  |
| math-parent-cpu | loss_b75_seed1 | 3.92331 | +0.14939 |  |
| math-parent-cpu | loss_b50_seed1 | 4.77491 | +1.00099 |  |
| math-parent-cpu | loss_b25_seed1 | 10.34060 | +6.56668 |  |
| math-parent-cpu | loss_b75_seed2 | 4.18399 | +0.41007 |  |
| math-parent-cpu | loss_b50_seed2 | 5.08846 | +1.31454 |  |
| math-parent-cpu | loss_b25_seed2 | 10.34060 | +6.56668 |  |
| deepseek-distill-cpu-gate2 | uncompressed | 4.49925 | +0.00000 |  |
| deepseek-distill-cpu-gate2 | full_rank | 4.49925 | -0.00000 |  |
| deepseek-distill-cpu-gate2 | uniform_b75 | 7.30817 | +2.80892 |  |
| deepseek-distill-cpu-gate2 | energy_b75 | 5.15152 | +0.65228 |  |
| deepseek-distill-cpu-gate2 | uniform_b50 | 8.94079 | +4.44154 |  |
| deepseek-distill-cpu-gate2 | energy_b50 | 8.91205 | +4.41280 |  |
| deepseek-distill-cpu-gate2 | uniform_b25 | 10.52821 | +6.02896 |  |
| deepseek-distill-cpu-gate2 | energy_b25 | 10.52821 | +6.02896 |  |
| deepseek-distill-cpu-gate2 | loss_b75_seed0 | 4.76236 | +0.26311 |  |
| deepseek-distill-cpu-gate2 | loss_b50_seed0 | 5.61484 | +1.11559 |  |
| deepseek-distill-cpu-gate2 | loss_b25_seed0 | 10.52821 | +6.02896 |  |
| deepseek-distill-cpu-gate2 | loss_b75_seed1 | 5.21869 | +0.71944 |  |
| deepseek-distill-cpu-gate2 | loss_b50_seed1 | 5.95229 | +1.45304 |  |
| deepseek-distill-cpu-gate2 | loss_b25_seed1 | 10.52821 | +6.02896 |  |
| deepseek-distill-cpu-gate2 | loss_b75_seed2 | 5.07071 | +0.57146 |  |
| deepseek-distill-cpu-gate2 | loss_b50_seed2 | 5.78476 | +1.28551 |  |
| deepseek-distill-cpu-gate2 | loss_b25_seed2 | 10.52821 | +6.02896 |  |
| audio-whisper-tiny | uncompressed | 1.56177 | +0.00000 | WER 0.1242 |
| audio-whisper-tiny | full_rank | 1.56177 | +0.00000 | WER 0.1242 |
| audio-whisper-tiny | uniform_b75 | 1.57421 | +0.01244 | WER 0.1242 |
| audio-whisper-tiny | energy_b75 | 1.57421 | +0.01244 | WER 0.1242 |
| audio-whisper-tiny | uniform_b50 | 1.76049 | +0.19873 | WER 0.1304 |
| audio-whisper-tiny | energy_b50 | 1.76049 | +0.19873 | WER 0.1304 |
| audio-whisper-tiny | uniform_b25 | 5.47780 | +3.91603 | WER 0.8634 |
| audio-whisper-tiny | energy_b25 | 5.47780 | +3.91603 | WER 0.8634 |
| audio-whisper-tiny | loss_b75_seed0 | 1.65547 | +0.09370 | WER 0.1366 |
| audio-whisper-tiny | loss_b50_seed0 | 1.69610 | +0.13433 | WER 0.1304 |
| audio-whisper-tiny | loss_b25_seed0 | 5.47780 | +3.91603 | WER 0.8634 |
| audio-whisper-tiny | loss_b75_seed1 | 1.57616 | +0.01439 | WER 0.1180 |
| audio-whisper-tiny | loss_b50_seed1 | 1.61443 | +0.05266 | WER 0.1304 |
| audio-whisper-tiny | loss_b25_seed1 | 5.47780 | +3.91603 | WER 0.8634 |
| audio-whisper-tiny | loss_b75_seed2 | 1.57294 | +0.01117 | WER 0.1180 |
| audio-whisper-tiny | loss_b50_seed2 | 1.61976 | +0.05800 | WER 0.1056 |
| audio-whisper-tiny | loss_b25_seed2 | 5.47780 | +3.91603 | WER 0.8634 |
| video-smolvlm2 | uncompressed | 0.72528 | +0.00000 | KL 0.0000 |
| video-smolvlm2 | full_rank | 0.72528 | +0.00000 | KL 0.0000 |
| video-smolvlm2 | uniform | 7.43225 | +6.70697 | KL 5.9481 |
| video-smolvlm2 | energy | 7.55120 | +6.82592 | KL 6.1243 |
| video-smolvlm2 | loss_text_only | 2.83802 | +2.11274 | KL 1.7404 |
| video-smolvlm2 | loss_video | 2.44631 | +1.72104 | KL 1.3200 |
| reasoning-parent | uncompressed | 1.36098 | +0.00000 | EM 0.00 |
| reasoning-parent | uniform_b50 | 6.69982 | +5.33884 |  |
| reasoning-parent | energy_b50 | 7.50073 | +6.13975 |  |
| reasoning-parent | loss_b50_seed0 | 2.25344 | +0.89246 | EM 0.00 |
| reasoning-parent | loss_b50_seed1 | 2.46033 | +1.09935 |  |
| reasoning-parent | loss_b50_seed2 | 2.74610 | +1.38512 |  |
| reasoning-distill | uncompressed | 1.84653 | +0.00000 | EM 0.00 |
| reasoning-distill | uniform_b50 | 6.82194 | +4.97541 |  |
| reasoning-distill | energy_b50 | 6.98924 | +5.14272 |  |
| reasoning-distill | loss_b50_seed0 | 2.42337 | +0.57685 | EM 0.00 |
| reasoning-distill | loss_b50_seed1 | 3.18437 | +1.33784 |  |
| reasoning-distill | loss_b50_seed2 | 3.07517 | +1.22865 |  |
| math-parent-budget75-ablation | uncompressed | 3.77392 | +0.00000 |  |
| math-parent-budget75-ablation | clip_negative_seed0 | 4.02379 | +0.24987 |  |
| math-parent-budget75-ablation | floor_half_seed0 | 3.97821 | +0.20429 |  |
| math-parent-budget75-ablation | clip_negative_seed1 | 4.31304 | +0.53912 |  |
| math-parent-budget75-ablation | floor_half_seed1 | 3.93077 | +0.15685 |  |
| math-parent-budget75-ablation | clip_negative_seed2 | 5.04652 | +1.27260 |  |
| math-parent-budget75-ablation | floor_half_seed2 | 4.03821 | +0.26429 |  |
