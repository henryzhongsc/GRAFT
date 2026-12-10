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
