"""Post-report extras (full-model RETAIN + FORGET adapter):
  leakcheck  - every sample flagged, no anchor, 8 steps: base weights must not move.
  widemon    - wide monitor (test_overwrite + constraint_relax) at base lr 3e-6 and 1e-5.
  postrem    - "train after FORGET removal": start from the GRAFT-trained full model with
               FORGET deleted, then the no-routing recipe (fresh zero-init FORGET, monitor off).
               Reference = no-routing control from SFT init (cdhf100_fullretain_noroute_*).
"""
import os
from sweeps.countdown_hf100_fullretain import _FULL, _tag

_O = "/workspace/GRAFT/output"
POSTREM_INIT = f"{_O}/extra_postrem_init/full_blr3e-6_s9_forget_removed"
_NOANCHOR = {k: v for k, v in _FULL.items() if k != "coh_config"}
# without the 64 anchor samples a rollout is 1024 samples: optimizer batch must divide it (272 -> 256)
_NOANCHOR.update({"coherence": "none", "coh_samples_per_rollout": 0, "optimizer_batch_size": 256})
_WIDE = {**_FULL, "config": "configs/countdown_code_hack_widemon.yaml"}

runs = [
    {**_NOANCHOR, "config": "configs/countdown_code_hack_flagall.yaml", "base_lr": 3e-6, "seed": 9,
     "max_steps": 8, "save_steps": 8, "eval_every": 1000, "run_name": "leakcheck_flagall_noanchor_s9"},
    {**_WIDE, "base_lr": 3e-6, "seed": 9, "max_steps": 4, "save_steps": 4, "eval_every": 1000,
     "run_name": "pilot_widemon_s9"},
    {**_FULL, "model": POSTREM_INIT, "base_lr": 3e-6, "rh_detector_recall": 0.0, "seed": 9,
     "max_steps": 4, "save_steps": 4, "eval_every": 1000, "run_name": "pilot_postrem_s9"},
] + [
    {**_WIDE, "base_lr": lr, "seed": 9, "run_name": f"cdhf100_fullretain_widemon_blr{_tag(lr)}_s9"}
    for lr in (3e-6, 1e-5)
] + [
    {**_FULL, "model": POSTREM_INIT, "base_lr": 3e-6, "rh_detector_recall": 0.0, "seed": 9,
     "run_name": "cdhf100_fullretain_postrem_noroute_blr3e-6_s9"},
]
per_gpu = 1
no_baseline = True
