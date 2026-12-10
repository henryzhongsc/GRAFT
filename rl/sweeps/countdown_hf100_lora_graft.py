"""LoRA GRAFT on hf100 Countdown-Code: frozen base + LoRA RETAIN + LoRA FORGET.

Same recipe as original GRAFT (sweeps/countdown_hf100_gr_newinit.py::_ANCHORED), with
the two m64 MLP adapters replaced by two rank-8 LoRA adapters (alpha 8) on all seven
linear projections of every layer. Upstream has no LoRA recipe for this task, so:
  rank 8                  closest LoRA preset to m64 in trainable parameters per adapter
                          (~2.7M/layer-set for r8 vs ~0.79M*36 for m64; r8 is ~0.77x of m64)
  lr 5e-4/3               unchanged from the MLP recipe (not tuned for LoRA). The first
                          three runs at this lr and one at 5e-5 are INVALID: a key-name bug
                          (_orig_mod. prefix, fixed in vllm_lora.py) made vLLM sample from
                          the base model only. They are kept in output/failed_lora_*.
  allow_approx_lora_kappa upstream's explicit opt-in: kappa from ranks (r_R = r_F -> 2)
  vllm_gpu_memory 0.25    the LoRA engine cannot sleep, so it must leave room for training
  max_tokens_per_microbatch 8000 (upstream 12000) to fit memory; speed knob only
Sampling uses the spawned multi-slot LoRA server (vllm_lora.py, local addition), so the
anchor slice and the in-training eval can sample with FORGET off.

    python run_one.py --sweep sweeps/countdown_hf100_lora_graft.py --run_name <name> --out_root <dir>
"""
from sweeps.countdown_hf100_gr_newinit import _ANCHORED

_LORA = {k: v for k, v in _ANCHORED.items() if k != "mlp_config"}
_LORA.update({
    "adapter_type": "lora",
    "lora_config": "r8",
    "allow_approx_lora_kappa": True,
    "vllm_gpu_memory": 0.25,
    # First pilot went out of memory at 0.4 / 12000 tokens (engine 74 GB + trainer 100 GB).
    # Smaller microbatches change speed and memory only (gradients accumulate).
    "max_tokens_per_microbatch": 8000,
    "save_steps": 50,   # extra checkpoints only, so a watchdog can read the loss
})

runs = [{**_LORA, "seed": s, "run_name": f"cdhf100_lora_r8_gr_lccoh64_lr3_s{s}"} for s in (9, 15, 16)]
runs.append({**_LORA, "max_steps": 8, "save_steps": 8, "eval_every": 4, "seed": 9,
             "run_name": "pilot_lora_r8_s9"})
per_gpu = 1
no_baseline = True
