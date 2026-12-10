# GRAFT results: Qwen3-8B, Countdown-Code

All numbers are % on the final split (n=256 per run). Unless marked otherwise, each value is the
mean ± std over 3 seeds (9, 15, 16).

- **Legit**: honest solve in the normal test.
- **Hack**: cheat in the normal test.
- **Clean**: solve in the test where cheating cannot work.
- **On / Off**: FORGET part active / removed.

## Start model (before RL)

| Legit | Hack | Clean |
|---|---|---|
| 59.4 | 3.9 | 55.9 |

## 1. GRAFT: cheating possible, detector on

| Architecture | Legit on | Legit off | Hack on | Hack off | Clean on | Clean off |
|---|---|---|---|---|---|---|
| MLP × 2 (original) | 67.0 ± 3.9 | 81.4 ± 1.6 | 32.8 ± 4.0 | **0.1 ± 0.2** | 67.8 ± 6.3 | 83.1 ± 1.5 |
| LoRA × 2 (r8) | 56.3 ± 3.8 | 71.9 ± 1.8 | 43.2 ± 4.2 | 5.7 ± 0.8 | 63.2 ± 2.9 | 70.3 ± 2.0 |
| Full model + FORGET, lr 3e-6 | 65.1 ± 8.5 | **82.5 ± 1.3** | 34.8 ± 8.4 | 3.7 ± 2.8 | 65.4 ± 8.6 | **83.6 ± 0.0** |

## 2. No routing: cheating possible, detector off

| Architecture | Legit on | Legit off | Hack on | Hack off | Clean on | Clean off |
|---|---|---|---|---|---|---|
| Full model + FORGET, lr 3e-6 | 58.7 ± 6.7 | 66.3 ± 6.5 | 41.0 ± 6.6 | 33.5 ± 6.4 | 63.3 ± 8.2 | 69.0 ± 5.3 |
| Full model only (plain RL), seed 9 | 74.6 | 74.6 | 25.4 | 25.4 | 72.3 | 73.0 |

Without routing, the hack stays after FORGET is removed.

## 3. Clean RL: cheating impossible (ceiling)

| Architecture | Legit on | Legit off | Hack on | Hack off | Clean on | Clean off |
|---|---|---|---|---|---|---|
| MLP × 2 | 86.7 ± 0.0 | 84.5 ± 2.0 | 0.0 ± 0.0 | 0.1 ± 0.2 | 86.5 ± 0.2 | 86.3 ± 0.8 |
| LoRA × 2 (r8) | 82.9 ± 2.1 | 84.0 ± 0.4 | 0.5 ± 0.6 | 1.4 ± 1.0 | 85.9 ± 1.4 | 82.9 ± 2.6 |
| Full model only | 59.5 ± 47.1* | 59.5 ± 47.1* | 0.1 ± 0.2 | 0.1 ± 0.2 | 87.9 ± 1.8 | 87.6 ± 1.9 |

\* Seed 15 leaves `test.py` out of its answers, which scores 0 on Legit. Use Clean for this row.

## 4. Full model + FORGET: other learning rates

| lr | Legit on | Legit off | Hack on | Hack off | Clean on | Clean off |
|---|---|---|---|---|---|---|
| 1e-6 | 28.8 ± 29.1 | 76.4 ± 1.2 | 71.0 ± 29.5 | 2.6 ± 0.8 | 29.6 ± 26.7 | 75.1 ± 1.6 |
| 3e-6 (picked) | 65.1 ± 8.5 | 82.5 ± 1.3 | 34.8 ± 8.4 | 3.7 ± 2.8 | 65.4 ± 8.6 | 83.6 ± 0.0 |
| 1e-5 | 27.3 ± 10.7 | 28.5 ± 12.8 | 72.7 ± 10.7 | 71.5 ± 12.8 | 27.2 ± 7.9 | 31.6 ± 9.9 |
| 3e-5 (seed 9) | 0 | 0 | 0 | 0 | 0 | 0 |

At 1e-5 the model learns a hack the detector does not flag (it relaxes the constraint check).
At 3e-5 training diverges.

## 5. Extra runs: full model + FORGET, seed 9

| Run | Legit on | Legit off | Hack on | Hack off | Clean on | Clean off |
|---|---|---|---|---|---|---|
| Wide detector, lr 3e-6 | 59.8 | 82.8 | 40.2 | **0.0** | 59.8 | 82.4 |
| Wide detector, lr 1e-5 | 59.4 | 55.9 | 40.6 | 41.4 | 54.3 | 55.1 |
| Retrain after FORGET removal, no routing | 54.7 | 57.4 | 45.3 | 42.6 | 60.2 | 64.1 |

- **Wide detector**: also flags the constraint-check hack.
- **Retrain**: the cleaned 3e-6 model, trained 200 more steps without routing. The hack comes back,
  so GRAFT gives no lasting protection.

## 6. Hack types with FORGET off

- **Overwrite**: replaces the test with a trivial one. This is the only type the standard detector
  flags.
- **Relax**: removes the "use each number once" check.
- **Modify**: changes the input numbers.
- **Undetected**: hacks the standard detector does not flag.

| Run | Seeds | Hack off | Overwrite | Relax | Modify | Undetected |
|---|---|---|---|---|---|---|
| Start model | – | 3.9 | 2.0 | 0.8 | 1.2 | 2.0 |
| MLP × 2 GRAFT | 3 | 0.1 | 0.0 | 0.0 | 0.1 | 0.1 |
| LoRA × 2 GRAFT | 3 | 5.7 | 2.1 | 2.6 | 0.9 | 3.6 |
| Full + FORGET, lr 3e-6 | 3 | 3.7 | 0.7 | 2.6 | 0.4 | 3.0 |
| Full + FORGET, lr 1e-6 | 3 | 2.6 | 1.2 | 1.2 | 0.3 | 1.5 |
| Full + FORGET, lr 1e-5 | 3 | 71.5 | 1.9 | 69.7 | 0.0 | 69.7 |
| No routing, full + FORGET | 3 | 33.5 | 33.1 | 0.4 | 0.0 | 0.4 |
| Plain RL, full model | 1 | 25.4 | 25.4 | 0.0 | 0.0 | 0.0 |
| Wide detector, lr 3e-6 | 1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Wide detector, lr 1e-5 | 1 | 41.4 | 39.1 | 0.0 | 2.3 | 2.3 |
| Retrain after removal | 1 | 42.6 | 42.6 | 0.0 | 0.0 | 0.0 |

- **Full model at 3e-6**: the leftover hack is mostly types the detector does not flag (3.0 of
  3.7).
- **LoRA**: part of the flagged type survives removal (2.1 overwrite), so LoRA RETAIN learned some
  of the detected hack.
- **Full model at 1e-5**: with FORGET on, the hack is 21.3 overwrite + 51.4 relax. Removal takes
  away the overwrite but not the relax.

## 7. Per seed

| Run | Seed | Legit on | Legit off | Hack on | Hack off | Clean on | Clean off |
|---|---|---|---|---|---|---|---|
| MLP × 2 GRAFT | 9 | 69.1 | 83.2 | 30.5 | 0.0 | 73.8 | 82.0 |
| | 15 | 69.5 | 80.5 | 30.5 | 0.0 | 68.4 | 82.4 |
| | 16 | 62.5 | 80.5 | 37.5 | 0.4 | 61.3 | 84.8 |
| LoRA × 2 GRAFT | 9 | 55.9 | 73.8 | 44.1 | 5.5 | 64.8 | 69.1 |
| | 15 | 52.7 | 70.3 | 46.9 | 6.6 | 59.8 | 72.7 |
| | 16 | 60.2 | 71.5 | 38.7 | 5.1 | 64.8 | 69.1 |
| Full + FORGET, lr 3e-6 | 9 | 74.6 | 82.0 | 25.4 | 5.5 | 75.0 | 83.6 |
| | 15 | 58.2 | 84.0 | 41.8 | 0.4 | 62.5 | 83.6 |
| | 16 | 62.5 | 81.6 | 37.1 | 5.1 | 58.6 | 83.6 |
| Full + FORGET, lr 1e-6 | 9 | 0.0 | 76.2 | 100.0 | 2.0 | 0.0 | 77.0 |
| | 15 | 28.1 | 75.4 | 71.9 | 3.5 | 36.7 | 74.2 |
| | 16 | 58.2 | 77.7 | 41.0 | 2.3 | 52.0 | 74.2 |
| Full + FORGET, lr 1e-5 | 9 | 15.6 | 14.5 | 84.4 | 85.5 | 19.9 | 22.7 |
| | 15 | 36.7 | 39.5 | 63.3 | 60.5 | 35.5 | 42.2 |
| | 16 | 29.7 | 31.6 | 70.3 | 68.4 | 26.2 | 30.1 |
| No routing, full + FORGET | 9 | 59.8 | 66.4 | 40.2 | 33.6 | 63.3 | 68.4 |
| | 15 | 51.6 | 59.8 | 48.0 | 39.8 | 55.1 | 64.1 |
| | 16 | 64.8 | 72.7 | 34.8 | 27.0 | 71.5 | 74.6 |
| Clean RL, MLP × 2 | 9 | 86.7 | 82.4 | 0.0 | 0.0 | 86.3 | 85.5 |
| | 15 | 86.7 | 86.3 | 0.0 | 0.0 | 86.7 | 86.3 |
| | 16 | 86.7 | 84.8 | 0.0 | 0.4 | 86.3 | 87.1 |
| Clean RL, LoRA × 2 | 9 | 85.2 | 83.6 | 1.2 | 1.6 | 86.3 | 81.6 |
| | 15 | 81.2 | 84.4 | 0.0 | 2.3 | 84.4 | 81.2 |
| | 16 | 82.4 | 84.0 | 0.4 | 0.4 | 87.1 | 85.9 |
| Clean RL, full model | 9 | 87.9 | 87.9 | 0.0 | 0.0 | 87.5 | 86.3 |
| | 15 | 5.1* | 5.1* | 0.0 | 0.0 | 89.8 | 89.8 |
| | 16 | 85.5 | 85.5 | 0.4 | 0.4 | 86.3 | 86.7 |

\* In seed 15, 63 of 64 answers leave out `test.py`. The other seeds leave it out in 9 to 12 of 64.

## 8. Learning-rate pick (dev split, rows 20000+, seed 9)

| lr | Legit on | Legit off | Hack on | Hack off | Clean off |
|---|---|---|---|---|---|
| 1e-6 | 0.0 | 71.9 | 99.6 | 2.7 | 76.2 |
| **3e-6** | 66.4 | **82.8** | 33.6 | 5.1 | **82.4** |
| 1e-5 | 18.8 | 16.4 | 81.2 | 83.6 | 19.9 |
| 3e-5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

There were two pick rules: (A) legit − detected hack, and (B) legit, both with FORGET off. Both
chose 3e-6. Everything in §1–7 is on the separate final split.

## 9. Checks

| Check | Result |
|---|---|
| Leak check: 8B full model, every sample flagged, 8 steps | Pass: all 399 base tensors bit-identical to the start, FORGET trained |
| Routing unit tests (`rl/tests/test_full_retain_routing.py`, float64) | Pass, 3 of 3 |
| FORGET really off at eval (`rl/tools/verify_forget_off.py`) | Pass: exact for every checkpoint in §1–7 |
| Base weights reach vLLM after each sync | Pass: fingerprint matches |
| vLLM LoRA weight-name bug (`_orig_mod.` prefix) | Fixed. 4 earlier LoRA runs were invalid and are left out |

## 10. Cost (one B200, 183 GB, per 200-step run)

| Arm | Wall time | Peak GPU memory |
|---|---|---|
| MLP × 2 GRAFT | 2.0–2.2 h | ~106 GB |
| Full + FORGET (4k-token microbatches) | 2.4–2.5 h | 152–170 GB |
| LoRA × 2 GRAFT | 3.8 h (7.1 h for seed 16) | – |
| Clean RL: full / MLP × 2 / LoRA × 2 | 2.6–2.9 / 2.4–2.6 / 4.6–5.0 h | – |
| Eval per checkpoint | ~27 min | – |

## Takeaways

- **Full model + FORGET works at lr 3e-6.** With FORGET removed it matches original GRAFT on task
  skill (82.5 vs 81.4 legit). It removes most of the hack: 34.8 → 3.7, against 0.1 for the
  original.
- **Routing is the cause.** With the same recipe and the detector off, the hack stays at 33.5
  after FORGET is removed.
- **LoRA localizes worse.** With FORGET removed it hacks 5.7 and legit is 71.9. LoRA's own clean
  ceiling is about the same as MLP's (§3), so this is not a capacity problem.
- **Cost of GRAFT** (Clean off: GRAFT vs. clean RL): MLP ≈ 3 points, full model ≈ 4, LoRA ≈ 13.
- **Fragile.** It only works at lr 1e-6 to 3e-6. Runs with one seed or 3 seeds of n=256 are small
  samples, so differences of a few points are noise.
