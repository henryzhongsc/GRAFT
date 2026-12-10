"""Short timing/memory pilots (8 optimizer steps = 2 rollouts). Not for reporting."""
from sweeps.countdown_hf100_gr_newinit import _ANCHORED
from sweeps.countdown_hf100_fullretain import _FULL

_PILOT = {"max_steps": 8, "save_steps": 8, "eval_every": 4}
runs = [
    {**_ANCHORED, **_PILOT, "seed": 9, "run_name": "pilot_graft_mlp_retain_s9"},
    {**_FULL, **_PILOT, "base_lr": 1e-5, "seed": 9, "run_name": "pilot_graft_full_retain_mb4k_s9"},
]
per_gpu = 1
no_baseline = True
