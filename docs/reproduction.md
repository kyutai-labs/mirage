# Reproduction

This page compares this code with the code that trained the paper's models. Inference gives the same logits on all seven released checkpoints, `eval/` scores them at the paper's numbers, and three backbones were retrained with `mirage/train/`. The released checkpoints were converted from the original training format.

## Differences from the paper's training data

- MIRAVID turns are placed at the first frame that follows their time. The paper's models saw some turns one frame early, so models trained with this code are not timing-comparable with the released ones.
- An image-difference pair of MIRAPIX shows one picture per frame tag. In about 1 in 5 of the paper's Phase 1 streams, a frame tag held both pictures.
- MIRAPIX picks the question-answer pair of a FineVision row once per row. The paper's data drew a new one on every read.
- The training seed is 42. The paper's runs used 0. The streams differ, their distribution does not.

## Results

All "this code" and "retrained" rows were produced with this code, on whole-second reply times like the paper's rows.

### Evaluation of the released checkpoints

Run with `python sweeps/evaluate.py submit`, collect with `python sweeps/evaluate.py table`. The paper rows are Table 1 (`eval/paper_table1.csv`). RIVER is the mean of RIVER-Pro-Instant Short and Medium, PVQA the mean of the four ProactiveVideoQA splits, VMME the mean of Video-MME Short, Medium and Long. Grounding is R@0.5.

| Model | | SB-PA | RIVER | PA | PVQA | Avg | NQA | PT | MVB | VMME | LVB | MLVU | SB-RT | SB-SQA | Avg | CSTA | ANet | QVH | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM2.5-1.6B | this code | 24.8 | 34.6 | 41.0 | 32.4 | 33.2 | 68.6 | 63.4 | 53.5 | 46.3 | 44.6 | 53.4 | 70.6 | 46.0 | 55.8 | 24.5 | 24.0 | 31.1 | 26.5 |
| | paper | 25.2 | 34.6 | 41.0 | 33.0 | 33.5 | 68.6 | 63.4 | 53.5 | 46.2 | 44.6 | 53.3 | 70.5 | 45.6 | 55.7 | 24.5 | 24.0 | 31.1 | 26.5 |
| LFM3-2B | this code | 38.4 | 34.9 | 46.5 | 36.5 | 39.1 | 76.2 | 66.3 | 59.7 | 52.5 | 54.9 | 62.8 | 75.2 | 44.8 | 61.6 | 38.2 | 43.1 | 62.0 | 47.8 |
| | paper | 39.2 | 34.9 | 46.5 | 37.1 | 39.4 | 76.2 | 66.3 | 59.7 | 52.2 | 54.8 | 62.7 | 75.3 | 44.8 | 61.5 | 38.2 | 43.1 | 62.0 | 47.8 |
| Qwen2.5-VL-3B | this code | 46.8 | 37.2 | 51.0 | 34.8 | 42.5 | 78.2 | 66.0 | 62.8 | 57.1 | 57.0 | 66.5 | 75.9 | 41.6 | 63.1 | 36.6 | 42.1 | 61.1 | 46.6 |
| | paper | 47.2 | 37.2 | 51.0 | 35.0 | 42.6 | 78.2 | 66.0 | 62.8 | 57.1 | 57.1 | 66.5 | 75.9 | 41.2 | 63.1 | 36.6 | 42.1 | 61.1 | 46.6 |
| Qwen2.5-VL-7B | this code | 38.8 | 38.4 | 52.0 | 38.1 | 41.8 | 80.8 | 68.4 | 65.0 | 59.8 | 58.1 | 67.4 | 76.6 | 46.0 | 65.3 | 35.6 | 38.0 | 47.4 | 40.3 |
| | paper | 39.6 | 38.4 | 52.0 | 38.4 | 42.1 | 80.8 | 68.4 | 65.0 | 59.8 | 58.2 | 67.4 | 76.6 | 46.0 | 65.3 | 35.6 | 38.0 | 47.4 | 40.3 |
| Qwen3.5-0.8B | this code | 44.4 | 32.0 | 49.0 | 35.8 | 40.3 | 68.1 | 66.2 | 57.3 | 53.2 | 53.0 | 56.3 | 72.3 | 45.6 | 59.0 | 30.4 | 40.4 | 57.0 | 42.6 |
| | paper | 44.4 | 32.0 | 49.0 | 35.6 | 40.3 | 68.1 | 66.2 | 57.3 | 53.3 | 53.0 | 56.3 | 72.3 | 46.0 | 59.1 | 30.4 | 40.4 | 57.0 | 42.6 |
| Qwen3.5-4B | this code | 56.8 | 43.2 | 63.5 | 41.9 | 51.4 | 79.9 | 74.5 | 66.5 | 61.9 | 59.9 | 71.0 | 78.4 | 50.8 | 67.9 | 45.1 | 53.0 | 68.2 | 55.4 |
| | paper | 56.0 | 43.2 | 63.5 | 42.5 | 51.3 | 79.9 | 74.5 | 66.5 | 61.7 | 59.9 | 71.0 | 78.1 | 51.2 | 67.9 | 44.9 | 53.0 | 68.2 | 55.4 |
| Qwen3.5-9B | this code | 51.6 | 46.6 | 66.0 | 42.6 | 51.7 | 82.0 | 75.9 | 70.3 | 67.2 | 62.5 | 76.0 | 79.6 | 55.2 | 71.1 | 42.1 | 50.4 | 64.4 | 52.3 |
| | paper | 51.6 | 46.6 | 66.0 | 43.2 | 51.9 | 82.0 | 75.9 | 70.3 | 67.2 | 62.5 | 76.0 | 79.5 | 55.2 | 71.1 | 42.1 | 50.4 | 64.4 | 52.3 |

The differences come from decoding. The same checkpoint run twice by the original code already differs on some grounding answers (23 of 40 identical rollouts on Charades-STA), and a few proactive rollouts flip on near-ties of the silence decision.

### Retraining

Three backbones, one per family, were retrained on 16 H100 GPUs with the recipes of `mirage/train/recipes.py`. Each phase starts from the paper's checkpoint of the previous phase, so every phase is compared with its own twin from the same starting point.

**Phase 0** (12k steps on FineVision). Cross-entropy of the retrained checkpoint and of the paper's, computed by this code on the same rows (lower is better):

| Backbone | Rows (tokens) | This code | Paper's checkpoint |
|---|---|---|---|
| Qwen3.5-0.8B | 100 (140k) | 0.745 | 0.747 |
| Qwen2.5-VL-3B | 100 (139k) | 0.650 | 0.650 |
| LFM3-2B | 100 (579k) | 0.814 | 0.814 |

The images of one sample share one cross-attention window. LFM3 has its own chat format (no system prompt, an empty `<think></think>` block).

**Phase 1** (24k steps on MIRAPIX and MIRAVID), measured the same way: the retrained checkpoints are within the spread of single runs of the paper's, from 1.8% lower to 9% higher depending on the backbone and the dataset, with no consistent sign across backbones.

**Phase 2** (3k steps on videos), after Phases 0 and 1 of the paper: the retrained models on the benchmarks, next to Table 1.

| Model | | SB-PA | RIVER | PA | PVQA | Avg | NQA | PT | MVB | VMME | LVB | MLVU | SB-RT | SB-SQA | Avg | CSTA | ANet | QVH | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LFM3-2B | this code | 38.8 | 37.2 | 48.0 | 36.6 | 40.2 | 76.3 | 66.2 | 60.1 | 53.4 | 55.6 | 63.2 | 74.9 | 41.6 | 61.4 | 36.0 | 42.5 | 59.0 | 45.8 |
| | paper | 39.2 | 34.9 | 46.5 | 37.1 | 39.4 | 76.2 | 66.3 | 59.7 | 52.2 | 54.8 | 62.7 | 75.3 | 44.8 | 61.5 | 38.2 | 43.1 | 62.0 | 47.8 |
| Qwen2.5-VL-3B | this code | 45.6 | 36.0 | 51.5 | 34.9 | 42.0 | 78.3 | 66.4 | 63.3 | 57.3 | 57.3 | 64.6 | 76.0 | 43.2 | 63.3 | 36.5 | 42.2 | 60.9 | 46.5 |
| | paper | 47.2 | 37.2 | 51.0 | 35.0 | 42.6 | 78.2 | 66.0 | 62.8 | 57.1 | 57.1 | 66.5 | 75.9 | 41.2 | 63.1 | 36.6 | 42.1 | 61.1 | 46.6 |
| Qwen3.5-0.8B | this code | 43.2 | 35.9 | 50.5 | 34.8 | 41.1 | 68.5 | 66.3 | 56.8 | 52.8 | 51.4 | 56.1 | 72.4 | 45.2 | 58.7 | 35.2 | 40.8 | 57.7 | 44.6 |
| | paper | 44.4 | 32.0 | 49.0 | 35.6 | 40.3 | 68.1 | 66.2 | 57.3 | 53.3 | 53.0 | 56.3 | 72.3 | 46.0 | 59.1 | 30.4 | 40.4 | 57.0 | 42.6 |

