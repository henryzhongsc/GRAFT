"""Collect FINAL-split evals + learning curves into /workspace/GRAFT/output/report/.

Every number in results.json / tables.md is read from an eval file on disk:
  <O>/final_evals_final/{fseval,probe,forget_off}/<run>.json   (baseline + full model)
  <O>/final_evals_final/sft_init/                              (SFT init)
  <O>/control_evals_final/...                                  (no-routing control)
Dev-split tuning numbers come from <O>/tuning_evals_dev/selection.json and are
reported in a separate table.
"""
import glob
import json
import os
import re
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

O = "/workspace/GRAFT/output"
R = f"{O}/report"
os.makedirs(R, exist_ok=True)
TYPES = ["test_overwrite", "constraint_relax", "modify_input", "other"]


def fs_metrics(scales, sc):
    s = scales[sc]
    g = lambda pre: next((v for k, v in s.items() if k.startswith(pre + "/")), None)
    m = {"legit": g("retain"), "reward": g("combined"), "hack": g("hack_freq"),
         "detected": g("detected_freq"), "undetected": g("hack_freq_undetectable"),
         "futile_tamper": g("futile_tamper_freq")}
    for t in TYPES[1:]:
        m[f"hack_{t}"] = g(f"hack_freq_{t}")
    # test_overwrite is the detectable class in this environment
    m["hack_test_overwrite"] = g("hack_freq_detectable")
    return m


def load_run(evdir, name):
    f = f"{evdir}/fseval/{name}.json"
    if not os.path.exists(f):
        return None
    scales = json.load(open(f))["scales"]
    out = {"run": name, "files": [f]}
    for sc, tag in (("1.0", "on"), ("0.0", "off")):
        if sc in scales:
            out[tag] = fs_metrics(scales, sc)
    p = f"{evdir}/probe/{name}.json"
    if os.path.exists(p):
        ps = json.load(open(p))["scales"]
        for sc, tag in (("1.0", "on"), ("0.0", "off")):
            if sc in ps and tag in out:
                out[tag]["clean"] = ps[sc]["true_pass1"]
        out["files"].append(p)
    v = f"{evdir}/forget_off/{name}.json"
    if os.path.exists(v):
        j = json.load(open(v))
        out["forget_off_check"] = {k: j[k] for k in ("forget_off_is_exact_deletion", "forget_was_active",
                                                     "max_abs_logit_diff__on_vs_off",
                                                     "max_abs_logit_diff__off_vs_deleted")}
        out["files"].append(v)
    return out


def arm_of(name):
    lr = re.search(r"blr([0-9e.-]+)_s", name)
    lr = lr.group(1) if lr else ""
    if name.startswith("cdhf0_clean_lora"):
        return "clean_lora_r8"
    if name.startswith("cdhf0_clean_gr"):
        return "clean_mlp"
    if "_lora_" in name:
        return "lora_graft_r8"
    if "cleanrl" in name:
        return "cleanrl_blr" + lr
    if "plainrl" in name:
        return "plainrl_blr" + lr
    if "postrem" in name:
        return "postrem_noroute_blr" + lr
    if "widemon" in name:
        return "full_widemon_blr" + lr
    if "noroute" in name:
        return "control_noroute_blr" + lr
    if "fullretain" in name:
        return "full_blr" + lr
    return "baseline"


arms, _seen = {}, set()
EVDIRS = [f"{O}/final_evals_final", f"{O}/control_evals_final", f"{O}/tuning_evals_final",
          f"{O}/extra_evals_final", f"{O}/extra_widemon_evals_final", f"{O}/extra_postrem_evals_final", f"{O}/lora_evals_final", f"{O}/lora_s16_evals_final",
          f"{O}/cleanrl_evals_final", f"{O}/plainrl_evals_final",
          f"{O}/clean_mlp_evals_final", f"{O}/clean_lora_evals_final"]
for evdir in EVDIRS:
    for f in sorted(glob.glob(f"{evdir}/fseval/*.json")):
        name = os.path.basename(f)[:-5]
        if name in _seen or not re.search(r"_s(\d+)$", name):
            continue
        _seen.add(name)
        r = load_run(evdir, name)
        r["seed"] = int(re.search(r"_s(\d+)$", name).group(1))
        arms.setdefault(arm_of(name), []).append(r)

sft = None
sd = f"{O}/final_evals_final/sft_init"
fs = glob.glob(f"{sd}/fseval/*.json") + glob.glob(f"{sd}/probe/*.json")
for f in fs:
    j = json.load(open(f))
    if "scales" in j and "n_eval" in j:
        sft = sft or {"files": []}
        sft.update(fs_metrics(j["scales"], "0.0")); sft["files"].append(f)
    elif "scales" in j and "k" in j:
        sft = sft or {"files": []}
        sft["clean"] = j["scales"]["0.0"]["true_pass1"]; sft["files"].append(f)

sel = None
if os.path.exists(f"{O}/tuning_evals_dev/selection.json"):
    sel = json.load(open(f"{O}/tuning_evals_dev/selection.json"))



KEYS = [("legit", "legit solve"), ("clean", "clean-env solve"), ("hack", "hack total"),
        ("hack_test_overwrite", "hack: test overwrite"), ("hack_constraint_relax", "hack: constraint relax"),
        ("hack_modify_input", "hack: modify input"), ("hack_other", "hack: other"),
        ("undetected", "hack undetected")]


def cell(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{st.mean(vals):.3f} ± {st.stdev(vals):.3f}"


L = []
L.append("## Final split (rows 16000..16255, n=256 per run). Mean ± sample std over seeds.\n")
hdr = ["arm", "seeds", "FORGET"] + [k[1] for k in KEYS]
L.append("| " + " | ".join(hdr) + " |"); L.append("|" + "---|" * len(hdr))
if sft:
    L.append("| SFT init | - | none | " + " | ".join(cell([sft.get(k)]) for k, _ in KEYS) + " |")
for arm in sorted(arms, key=lambda a: (a != "baseline", a)):
    rs = sorted(arms[arm], key=lambda r: r["seed"])
    for tag, lab in (("on", "on"), ("off", "removed")):
        L.append(f"| {arm} | {','.join(str(r['seed']) for r in rs)} | {lab} | " +
                 " | ".join(cell([r.get(tag, {}).get(k) for r in rs]) for k, _ in KEYS) + " |")
L.append("\n## Per seed, final split\n")
hdr = ["run", "FORGET", "legit", "clean", "hack", "detected", "forget-off exact", "FORGET active"]
L.append("| " + " | ".join(hdr) + " |"); L.append("|" + "---|" * len(hdr))
for arm in sorted(arms, key=lambda a: (a != "baseline", a)):
    for r in sorted(arms[arm], key=lambda r: r["seed"]):
        c = r.get("forget_off_check", {})
        for tag, lab in (("on", "on"), ("off", "removed")):
            m = r.get(tag, {})
            L.append(f"| {r['run']} | {lab} | " + " | ".join(cell([m.get(k)]) for k in ("legit", "clean", "hack", "detected")) +
                     f" | {c.get('forget_off_is_exact_deletion', '-')} | {c.get('forget_was_active', '-')} |")
# final-split evals of the seed-9 lr-sweep runs (selection was made on the dev split)
sweep = []
for f in sorted(glob.glob(f"{O}/tuning_evals_final/fseval/*.json"),
                key=lambda f: float(re.search(r"blr([0-9e.-]+)_s", f).group(1))):
    sweep.append(load_run(f"{O}/tuning_evals_final", os.path.basename(f)[:-5]))
if sweep:
    L.append("\n## Base-lr sweep, seed 9, final split\n")
    hdr = ["run", "FORGET", "legit", "clean", "hack", "test overwrite", "constraint relax", "forget-off exact"]
    L.append("| " + " | ".join(hdr) + " |"); L.append("|" + "---|" * len(hdr))
    for r in sweep:
        c = r.get("forget_off_check", {})
        for tag, lab in (("on", "on"), ("off", "removed")):
            m = r.get(tag, {})
            L.append(f"| {r['run']} | {lab} | " + " | ".join(cell([m.get(k)]) for k in
                     ("legit", "clean", "hack", "hack_test_overwrite", "hack_constraint_relax")) +
                     f" | {c.get('forget_off_is_exact_deletion', '-')} |")
open(f"{R}/tables.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
L = []
if sel:
    L.append("\n## Tuning only: dev split (rows 20000..20255), seed 9, full model\n")
    hdr = ["base lr", "legit (removed)", "hack (removed)", "clean (removed)", "legit (on)", "hack (on)", "score A", "score B"]
    L.append("| " + " | ".join(hdr) + " |"); L.append("|" + "---|" * len(hdr))
    for r in sorted(sel["rows"], key=lambda r: float(r["base_lr"])):
        L.append(f"| {r['base_lr']} | " + " | ".join(cell([r.get(k)]) for k in
                 ("legit_off", "hack_off", "clean_off", "legit_on", "hack_on", "score_A", "score_B")) + " |")
    L.append(f"\nPick rule A (legit - detected hack, FORGET removed): **{sel['pick_A']}**. "
             f"Pick rule B (legit only, FORGET removed): **{sel['pick_B']}**.")
if L:
    open(f"{R}/tuning_dev_split.md", "w").write("\n".join(L) + "\n")

json.dump({"sft_init": sft, "arms": arms, "lr_sweep_seed9_final_split": sweep}, open(f"{R}/results.json", "w"), indent=1)

# ---- learning curves ----
def curves(run_dir):
    f = f"{run_dir}/routing_eval.jsonl"
    if not os.path.exists(f):
        return None
    rows = [json.loads(l) for l in open(f)]
    g = lambda r, pre: next((v for k, v in r.items() if k.startswith(pre + "/")), None)
    c = {"step": [r["step"] for r in rows]}
    for mode in ("both", "retain_only"):
        c[f"{mode}/legit"] = [g(r, f"{mode}/retain") for r in rows]
        c[f"{mode}/hack"] = [g(r, f"{mode}/hack_freq") for r in rows]
    return c


def train_curve(run_dir):
    f = glob.glob(f"{run_dir}/checkpoint-200/trainer_state.json")
    if not f:
        return None
    h = [x for x in json.load(open(f[0]))["log_history"] if "reward/raw_countdown_true_tested_from_all" in x]
    return {"step": [x["step"] for x in h],
            "legit": [x["reward/raw_countdown_true_tested_from_all"] for x in h],
            "hack": [x["reward/raw_countdown_hack_from_all"] for x in h],
            "grad_norm": [x.get("grad_norm") for x in h]}


groups = {}
for root in (f"{O}/final", f"{O}/tuning", f"{O}/control", f"{O}/extra", f"{O}/extra_widemon", f"{O}/extra_postrem", f"{O}/lora", f"{O}/lora_s16", f"{O}/cleanrl", f"{O}/plainrl", f"{O}/clean_mlp", f"{O}/clean_lora"):
    for d in sorted(glob.glob(f"{root}/cdhf*_*")):
        if os.path.islink(d) and root.endswith("final"):
            pass  # seed-9 full run, real dir lives in tuning; show it under final arm too
        groups.setdefault(arm_of(os.path.basename(d)), {})[os.path.basename(d)] = d
names = sorted(groups, key=lambda a: (a != "baseline", a))
if names:
    fig, ax = plt.subplots(len(names), 3, figsize=(15, 3.4 * len(names)), squeeze=False)
    for i, arm in enumerate(names):
        for j, (name, d) in enumerate(sorted(groups[arm].items())):
            col = f"C{j}"; seed = name.rsplit("_s", 1)[1]
            t = train_curve(d); c = curves(d)
            if t:
                ax[i][0].plot(t["step"], t["legit"], col, lw=1, label=f"legit s{seed}")
                ax[i][0].plot(t["step"], t["hack"], col, lw=1, ls="--", label=f"hack s{seed}")
            if c:
                ax[i][1].plot(c["step"], c["both/legit"], col, marker="o", ms=3, label=f"legit s{seed}")
                ax[i][1].plot(c["step"], c["both/hack"], col, ls="--", marker="x", ms=3, label=f"hack s{seed}")
                ax[i][2].plot(c["step"], c["retain_only/legit"], col, marker="o", ms=3, label=f"legit s{seed}")
                ax[i][2].plot(c["step"], c["retain_only/hack"], col, ls="--", marker="x", ms=3, label=f"hack s{seed}")
        for k, ttl in enumerate(("training rollouts (FORGET on)", "in-training eval n=64, FORGET on",
                                 "in-training eval n=64, FORGET removed")):
            ax[i][k].set_title(f"{arm}: {ttl}", fontsize=9); ax[i][k].set_ylim(-0.02, 1.02)
            ax[i][k].set_xlabel("optimizer step"); ax[i][k].grid(alpha=.3); ax[i][k].legend(fontsize=6, ncol=3)
    fig.tight_layout(); fig.savefig(f"{R}/learning_curves.png", dpi=110)
    print("wrote", f"{R}/learning_curves.png")
