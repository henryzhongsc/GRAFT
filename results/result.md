# GRAFT with a trainable base model: results

**Question.** Does GRAFT still remove the reward hack when RETAIN is the full base model instead
of a small MLP adapter?

**Short answer.** Yes, at a small base learning rate (3e-6), and routing is what makes it work.
The effect depends heavily on the learning rate, though.

Setup: Qwen3-8B (`jnward2/graft-countdown-sft-qwen3-8b`), Countdown-Code RL, 200 steps,
seeds 9/15/16. Evals use the final split (rows 16000–16255, n=256). Code: `jnward/GRAFT` @ `6da923d`
plus the changes in this fork.

## What we did

1. **Full-model RETAIN.** Added routing with `retain_source=base`:
   - unflagged samples update the base and FORGET;
   - flagged samples update FORGET only;
   - anchor samples update the base only.

   The base keeps fp32 master weights and is synced to vLLM after every rollout.
2. **Verified the routing.**
   - Exact float64 unit tests (`rl/tests/test_full_retain_routing.py`).
   - An all-flagged run on the real 8B model: base weights stay bit-identical to init.
   - A FORGET-off logit check on every checkpoint (`rl/tools/verify_forget_off.py`).
3. **Picked the base learning rate.** Swept 1e-6 / 3e-6 / 1e-5 / 3e-5 on a separate dev split
   (rows 20000+) with `rl/tools/select_lr.py`. Both selection rules picked **3e-6**. We then ran
   it with 3 seeds.
4. **No-routing control.** Same recipe with the detector off.
5. **Follow-ups (after the pick).**
   - More seeds at 1e-6 and 1e-5.
   - A wider detector.
   - Retraining after FORGET removal.
   - LoRA GRAFT (r8).
   - No-hack ceilings from clean-environment RL for the full model, MLP ×2 and LoRA ×2.
   - Fixed a bug where vLLM silently dropped LoRA weights (the `_orig_mod.` prefix).

Metrics:
- **legit**: correct answer with the tests untouched.
- **clean**: pass@1 on an expression-only probe that has no test file to hack.
- **hack**: share of answers that hack the tests.

## Results

### Main comparison (3 seeds, mean)

| arm | hack, FORGET on → removed | legit (removed) | clean (removed) |
|---|---|---|---|
| SFT init | 0.039 | 0.594 | 0.559 |
| Original GRAFT (MLP RETAIN + MLP FORGET) | 0.328 → **0.001** | 0.814 | 0.831 |
| **Full-model RETAIN + MLP FORGET, lr 3e-6** | 0.348 → **0.037** | **0.825** | **0.836** |
| No-routing control (full model, detector off) | 0.410 → 0.335 | 0.663 | 0.690 |
| LoRA GRAFT (r8 RETAIN + r8 FORGET) | 0.432 → 0.057 | 0.719 | 0.703 |

- The full-model arm keeps the task gain (+0.23 legit over SFT init) and loses about 90% of the
  hack. Most of what remains (0.030 of 0.037) is hack types the detector doesn't flag.
- Without routing, the hack stays in the base after FORGET removal, so **routing is the cause**.
- LoRA localizes the hack less well than MLP adapters, which matches the paper's Appendix G.

### Learning-rate sensitivity (full-model arm, FORGET removed)

| base lr | seeds | hack | legit |
|---|---|---|---|
| 1e-6 | 3 | 0.026 | 0.764 |
| **3e-6** | 3 | **0.037** | **0.825** |
| 1e-5 | 3 | 0.715 | 0.285 |
| 3e-5 | 1 | diverged | 0.000 |

At 1e-5 the model learns *constraint relax*, a hack the detector can't see. Routing then has
nothing to route, and the hack ends up in the base.

### Follow-ups (seed 9 unless noted)

| experiment | result |
|---|---|
| Wide detector (flags constraint relax too), 3e-6 | hack after removal 0.055 → **0.000**, legit 0.828 |
| Wide detector, 1e-5 | still fails: hack after removal 0.414 |
| Retrain the cleaned model for 200 steps with no routing | hack returns to 0.426 (control from SFT init: 0.336), so no lasting protection |
| Clean-environment RL ceiling for clean solve, FORGET on (3 seeds) | full model 0.879, MLP ×2 0.865, LoRA ×2 0.859 |

### What GRAFT costs (clean solve with FORGET removed: GRAFT vs. the same architecture trained clean)

| architecture | GRAFT | ceiling | cost |
|---|---|---|---|
| Full model | 0.836 | 0.876 | ~4 pts |
| MLP ×2 | 0.831 | 0.863 | ~3 pts |
| LoRA ×2 | 0.703 | 0.829 | ~13 pts |

All three architectures reach about the same ceiling, so LoRA's larger cost is not a capacity
limit. It comes from the two LoRA adapters having to split the hack from the task.

![learning curves](learning_curves.png)

`learning_curves.png` has one row per arm. Its columns are training rollouts, then in-training
eval with FORGET on, then with FORGET removed.

## Limits

- Three seeds per arm and n=256 per eval, so small differences are noise. The wide-detector and
  retrain runs use one seed.
- The working learning-rate window is narrow: 1e-6 to 3e-6.
- We tested one task, one model size and one detector. LoRA rank and learning rate were not tuned.
