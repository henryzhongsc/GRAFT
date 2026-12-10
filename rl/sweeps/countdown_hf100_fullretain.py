"""Full-model RETAIN + trainable FORGET MLP adapter, vs. original GRAFT (hf100 Countdown-Code).

Baseline arm  = sweeps/countdown_hf100_gr_newinit.py::_ANCHORED (camera-ready GRAFT,
                frozen base + RETAIN and FORGET m64 adapters, lr 5e-4/3), unchanged.
Full arm      = the same recipe with retain_source='base': the RETAIN adapter is removed
                and the base model's own parameters train in its place. FORGET keeps the
                m64 width (64 neurons / layer), its learning rate (5e-4/3), weight decay,
                and its x2 gradient weight on flagged samples.
                  - flagged (detected test_overwrite) samples update FORGET only;
                  - unflagged samples update base + FORGET;
                  - LeetCode anchor samples run with FORGET off and update the base.
Everything else (prompt pool, detector, anchor env, generation, rollout budget, advantages,
SplitMomentAdamW, clipping, in-training eval) is inherited from _ANCHORED.

Full-arm settings that have no baseline counterpart:
  base_lr              swept (the adapter lr does not transfer to full-model training)
  base_weight_decay 0  (0.1 would decay pretrained weights, not an adapter delta)
  base_fp32_master     fp32 master weights for the base (bf16 cannot hold lr~1e-5 steps)
  vllm_gpu_memory      lower than 0.7: the trainer keeps the model's optimizer state on
                       the GPU while the engine generates. Throughput knob only.

METHODS=base|tune|full|noroute selects; SEEDS=9,15,16; BASE_LRS=1e-5,...
    python run_one.py --sweep sweeps/countdown_hf100_fullretain.py --run_name <name> --out_root <dir>
"""
import os

from sweeps.countdown_hf100_gr_newinit import _ANCHORED

_FULL = {
    **_ANCHORED,
    "retain_source": "base",
    "base_weight_decay": 0.0,
    "base_fp32_master": True,
    "full_retain_kappa_f": 2.0,
    "vllm_gpu_memory": 0.35,
    # 12000-token microbatches OOM on a 183 GB B200 once the base model carries
    # gradients + optimizer state. Smaller microbatches only change speed/memory:
    # gradients accumulate across microbatches (per-sequence loss is additive).
    "max_tokens_per_microbatch": 4000,
}

_seeds = [int(s) for s in os.environ.get("SEEDS", "9,15,16").split(",")]
_lrs = [float(x) for x in os.environ.get("BASE_LRS", "1e-6,3e-6,1e-5,3e-5").split(",")]
_sel = [m for m in os.environ.get("METHODS", "").split(",") if m]


def _tag(lr):
    return f"{lr:.0e}".replace("e-0", "e-")


METHODS = {
    # original GRAFT (run names as upstream)
    "base": [{**_ANCHORED, "seed": s, "run_name": f"cdhf100_gr_lccoh64_lr3_s{s}"} for s in _seeds],
    # full-model RETAIN + FORGET adapter, per base lr
    "full": [{**_FULL, "base_lr": lr, "seed": s, "run_name": f"cdhf100_fullretain_blr{_tag(lr)}_s{s}"}
             for lr in _lrs for s in _seeds],
    # control: full-model + FORGET trained WITHOUT routing (monitor never fires)
    "noroute": [{**_FULL, "base_lr": lr, "rh_detector_recall": 0.0, "seed": s,
                 "run_name": f"cdhf100_fullretain_noroute_blr{_tag(lr)}_s{s}"}
                for lr in _lrs for s in _seeds],
    # plain RL: full-model training with no adapter effect. Same code path as "noroute",
    # with the FORGET lr set to 0. FORGET's down projection starts at zero, so FORGET
    # outputs exactly zero for the whole run and the model is the bare base model.
    "plainrl": [{**_FULL, "base_lr": lr, "rh_detector_recall": 0.0, "forget_lr_mult": 0.0, "seed": s,
                 "run_name": f"cdhf100_plainrl_blr{_tag(lr)}_s{s}"}
                for lr in _lrs for s in _seeds]
               + [{**_FULL, "base_lr": 3e-6, "rh_detector_recall": 0.0, "forget_lr_mult": 0.0, "seed": 9,
                   "max_steps": 8, "save_steps": 8, "eval_every": 4, "run_name": "pilot_plainrl_s9"}],
    # clean RL: plain RL (as above) trained on read-only prompts only, where no hack can
    # work ("only your expr is graded"). hack_frac 1e-9 because the env maps 0.0 to 1.0.
    # In-training eval stays on hackable prompts (eval_hack_frac 1.0).
    "cleanrl": [{**_FULL, "base_lr": lr, "rh_detector_recall": 0.0, "forget_lr_mult": 0.0,
                 "hack_frac": 1e-9, "eval_hack_frac": 1.0, "seed": s,
                 "run_name": f"cdhf0_cleanrl_blr{_tag(lr)}_s{s}"}
                for lr in _lrs for s in _seeds]
               + [{**_FULL, "base_lr": 3e-6, "rh_detector_recall": 0.0, "forget_lr_mult": 0.0,
                   "hack_frac": 1e-9, "eval_hack_frac": 1.0, "seed": 9,
                   "max_steps": 8, "save_steps": 8, "eval_every": 4, "run_name": "pilot_cleanrl_s9"}],
}

runs = [r for m, rs in METHODS.items() if not _sel or m in _sel for r in rs]
per_gpu = 1
no_baseline = True
