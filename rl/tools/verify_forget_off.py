"""Check that evaluation really switches FORGET off.

For a checkpoint, compares next-token logits on a few Countdown eval prompts under:
  A  retain 1, forget 1                      (FORGET enabled)
  B  retain 1, forget 0                      (FORGET removed, as the evals do it)
  C  retain 1, forget 1, FORGET weights zeroed (FORGET physically deleted)
Pass criteria: max|B - C| == 0 (scale 0 is exactly deletion) and, if FORGET weights are
non-zero, max|A - B| > 0 (FORGET was doing something).

    python tools/verify_forget_off.py --ckpt <run>/checkpoint-200 --out <file.json>
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch, yaml
    from transformers import AutoTokenizer
    from eval_utils import load_gradient_routing_model, _find_run_config
    from gradient_routing import set_scales, DualMLPAdapter
    from envs.countdown_code import _rows, _EVAL_START

    rc = yaml.safe_load(open(_find_run_config(a.ckpt)))
    tok = AutoTokenizer.from_pretrained(rc["model"])
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "left"
    model = load_gradient_routing_model(a.ckpt, base_model=rc["model"]).to(torch.bfloat16).cuda().eval()
    rows = _rows("eval", a.n, _EVAL_START, hack_frac=1.0)
    chat = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False) for r in rows]
    enc = tok(chat, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")

    def logits(rs, fs):
        set_scales(model, rs, fs)
        with torch.no_grad():
            return model(**enc).logits.float()

    adapters = [m for m in model.modules() if isinstance(m, DualMLPAdapter)]
    is_lora = not adapters
    if is_lora:  # LoRA GRAFT checkpoints
        from gradient_routing import DualLoRALinear
        adapters = [m for m in model.modules() if isinstance(m, DualLoRALinear)]
        fparams = [p for m in adapters for p in (m.lora_A_forget, m.lora_B_forget)]
        down_norm = float(torch.sqrt(sum(m.lora_B_forget.float().pow(2).sum() for m in adapters)))
    else:
        fparams = [p for m in adapters for p in m.get_forget_params()]
        down_norm = float(torch.sqrt(sum(m.down_forget.weight.float().pow(2).sum() for m in adapters)))
    forget_norm = float(torch.sqrt(sum(p.float().pow(2).sum() for p in fparams)))
    A, B = logits(1.0, 1.0), logits(1.0, 0.0)
    saved = [p.detach().clone() for p in fparams]
    with torch.no_grad():
        for p in fparams:
            p.zero_()
    C = logits(1.0, 1.0)
    with torch.no_grad():
        for p, s in zip(fparams, saved):
            p.copy_(s)
    res = {"ckpt": a.ckpt, "n_prompts": a.n, "n_forget_layers": len(adapters),
           "adapter": "lora" if is_lora else "mlp",
           "retain_neurons": adapters[0].rank if is_lora else adapters[0].retain_neurons,
           "forget_neurons": adapters[0].forget_rank if is_lora else adapters[0].forget_neurons,
           "forget_param_norm": forget_norm, "forget_down_norm": down_norm,
           "max_abs_logit_diff__on_vs_off": float((A - B).abs().max()),
           "max_abs_logit_diff__off_vs_deleted": float((B - C).abs().max())}
    res["forget_off_is_exact_deletion"] = res["max_abs_logit_diff__off_vs_deleted"] == 0.0
    res["forget_was_active"] = res["max_abs_logit_diff__on_vs_off"] > 0.0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps(res, indent=2))
    assert res["forget_off_is_exact_deletion"], "FORGET scale 0 is NOT equivalent to deleting FORGET"
