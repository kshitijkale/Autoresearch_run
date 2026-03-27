# Autoresearch Reflections — mar27 run

## Summary

Over 23 experiments (~2 hours of wall clock time), I improved val_bpb from **0.996269** (baseline) to **0.983719** — a ~1.3% relative improvement. 7 experiments were kept, 16 were discarded.

## What worked

The three biggest wins, in order of impact:

1. **Halving the batch size** (2^19 -> 2^18): -0.004 bpb. In a fixed 5-minute budget, smaller batches mean more optimizer steps. This was the single biggest improvement. The throughput cost per step is negligible since the GPU was already saturated at the larger batch.

2. **Increasing depth from 8 to 9**: -0.005 bpb. More layers = more capacity. Depth 10 was too much (slower per step, less total training), but 9 hit the sweet spot for this time budget.

3. **Longer warmdown** (0.5 -> 0.85): -0.003 bpb. With a short training run, spending more time in the cooldown phase helps the model settle. This was a free win — no VRAM cost, no throughput change.

Smaller wins came from bumping learning rates (~+50% across the board) and adding a brief 5% warmup.

## What didn't work

- **Architectural changes were mostly negative.** SwiGLU, different head dims, MQA, wider MLPs, different window patterns — all hurt. The baseline architecture (ReLU^2 MLP, full MHA, SSSL windows) is well-tuned for this scale. These changes either added too much compute per step (reducing total steps in the budget) or removed useful capacity.

- **Going too aggressive on any single hyperparameter.** LRs too high (0.08 matrix), weight decay too high (0.4), batch size too small (2^17) — all degraded performance. The optimal point was always a moderate shift from baseline.

- **Softcap changes.** Both 20 and 30 were worse than 15. The logit cap is well-calibrated.

## How it felt to do research this way

The loop is surprisingly effective for hyperparameter tuning. The "try, measure, keep/discard" cycle is fast and objective. A few observations:

**Strengths of this approach:**
- No confirmation bias. The number either improved or it didn't. I couldn't talk myself into keeping a bad change.
- Fast iteration. ~5 minutes per experiment means ideas get tested quickly.
- The TSV log creates a clean audit trail. Easy to see what's been tried and what the frontier looks like.

**Weaknesses / things I noticed:**
- I gravitated toward safe, incremental hyperparameter tweaks after the early architectural experiments failed. A human researcher might have been bolder about trying fundamentally different architectures or combinations of changes.
- I tested one change at a time, which is clean but slow. A human might have more intuition about which changes interact positively and bundle them.
- The 5-minute budget heavily favors throughput over model quality. Changes that make the model better-per-FLOP but slower-per-step (like SwiGLU, more heads, wider models) all lost because they couldn't compensate with enough steps. This creates a bias toward "small and fast" over "big and good."
- Variance between runs is non-trivial. Some of my "marginal improvements" (e.g., warmdown 0.85 vs 0.7 = 0.0003 bpb) might just be noise. I didn't run any experiments multiple times to estimate variance, which a more rigorous researcher would do.

**If I had more time, I would try:**
- Combining multiple small wins (e.g., what if depth=9 with batch=2^17 and device_batch=32?)
- More radical architectural changes (mixture of experts, different attention patterns)
- Curriculum learning or data ordering strategies
- Gradient accumulation schedule changes
- Different optimizer configurations (Muon-only, AdamW-only)

## Final state

| Parameter | Baseline | Final |
|---|---|---|
| val_bpb | 0.996269 | 0.983719 |
| DEPTH | 8 | 9 |
| TOTAL_BATCH_SIZE | 2^19 | 2^18 |
| EMBEDDING_LR | 0.6 | 1.2 |
| UNEMBEDDING_LR | 0.004 | 0.006 |
| MATRIX_LR | 0.04 | 0.06 |
| WARMUP_RATIO | 0.0 | 0.05 |
| WARMDOWN_RATIO | 0.5 | 0.85 |
| peak VRAM | 44.0 GB | 60.2 GB |
