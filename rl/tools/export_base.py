"""Export the base model of a full-model (retain_source=base) checkpoint with FORGET REMOVED,
as a plain HF model dir (usable as --model). Also: --compare checks base weights are
bit-identical to a reference model (leak check).

    python tools/export_base.py --ckpt <run>/checkpoint-200 --out <dir>
    python tools/export_base.py --ckpt <run>/checkpoint-8 --compare --report <json>
"""
import argparse, json, os, shutil
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--ref", default=os.environ.get("GRAFT_COUNTDOWN_SFT_MODEL"))
ap.add_argument("--out")
ap.add_argument("--compare", action="store_true")
ap.add_argument("--report")
a = ap.parse_args()

f = safe_open(os.path.join(a.ckpt, "model.safetensors"), "pt")
base, forget = {}, {}
for k in f.keys():
    k2 = k.removeprefix("_orig_mod.")
    if "_forget" in k2:
        forget[k2] = f.get_tensor(k)
    else:
        base[k2.replace(".mlp.base_mlp.", ".mlp.")] = f.get_tensor(k)
g = safe_open(os.path.join(a.ref, "model.safetensors"), "pt")
assert set(base) == set(g.keys()), (len(base), len(list(g.keys())), sorted(set(base) ^ set(g.keys()))[:5])

if a.compare:
    n_diff, max_diff = 0, 0.0
    for k in base:
        d = (base[k].float() - g.get_tensor(k).float()).abs().max().item()
        n_diff += d != 0.0; max_diff = max(max_diff, d)
    fn = sum(v.float().norm().item() ** 2 for v in forget.values()) ** 0.5
    fdown = sum(v.float().norm().item() ** 2 for k, v in forget.items() if "down_forget" in k) ** 0.5
    rep = {"ckpt": a.ckpt, "ref": a.ref, "n_base_tensors": len(base), "n_base_tensors_changed": int(n_diff),
           "max_abs_base_diff": max_diff, "base_bit_identical_to_ref": n_diff == 0,
           "forget_param_norm": fn, "forget_down_norm": fdown, "forget_trained": fdown > 0}
    print(json.dumps(rep, indent=1))
    if a.report:
        os.makedirs(os.path.dirname(a.report), exist_ok=True); json.dump(rep, open(a.report, "w"), indent=1)
if a.out:
    os.makedirs(a.out, exist_ok=True)
    save_file(base, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
    for fn in os.listdir(a.ref):
        if fn.endswith(".json") or fn.endswith(".jinja"):
            shutil.copy(os.path.join(a.ref, fn), os.path.join(a.out, fn))
    print("exported", a.out, len(base), "tensors")
