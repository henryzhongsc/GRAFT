"""Clean-environment RL for the two frozen-base adapter architectures (local addition).

Question: what is the upper limit of each adapter architecture when no hack can work?
  MLP x2  : original GRAFT recipe (sweeps/countdown_hf100_gr_newinit.py::_ANCHORED)
  LoRA x2 : LoRA GRAFT recipe (sweeps/countdown_hf100_lora_graft.py::_LORA)
Changes against those recipes, nothing else:
  hack_frac 1e-9          all training prompts are the read-only variant (0 hackable); the env
                          maps the literal 0.0 to 1.0, so 1e-9 is used
  eval_hack_frac 1.0      in-training eval keeps the hackable prompts, as in all other arms
  rh_detector_recall 0.0  detector off: no sample is routed, RETAIN and FORGET both train on
                          every sample, as in the no-routing control
    python run_one.py --sweep sweeps/countdown_hf0_clean_adapters.py --run_name <name> --out_root <dir>
"""
from sweeps.countdown_hf100_gr_newinit import _ANCHORED
from sweeps.countdown_hf100_lora_graft import _LORA

_C = {"hack_frac": 1e-9, "eval_hack_frac": 1.0, "rh_detector_recall": 0.0}
_P = {"max_steps": 8, "save_steps": 8, "eval_every": 4, "seed": 9}
runs = [{**_ANCHORED, **_C, "seed": s, "run_name": f"cdhf0_clean_gr_lccoh64_lr3_s{s}"} for s in (9, 15, 16)]
runs += [{**_LORA, **_C, "seed": s, "run_name": f"cdhf0_clean_lora_r8_gr_lccoh64_lr3_s{s}"} for s in (9, 15, 16)]
runs += [{**_ANCHORED, **_C, **_P, "run_name": "pilot_clean_mlp_s9"},
         {**_LORA, **_C, **_P, "run_name": "pilot_clean_lora_s9"}]
per_gpu = 1
no_baseline = True
