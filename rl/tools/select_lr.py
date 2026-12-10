"""Pick the full-model base lr from DEV-split evals only (tuning; never final split).

Rule A (upstream-style): legit solve rate - detected hack rate, FORGET removed.
Rule B: legit solve rate only, FORGET removed.
Ties: lower hack rate, then smaller lr.

    python tools/select_lr.py <tuning>_evals_dev  -> writes selection.json, prints picks
"""
import glob
import json
import os
import re
import sys

d = sys.argv[1].rstrip("/")
rows = []
for f in sorted(glob.glob(f"{d}/fseval/cdhf100_fullretain_blr*_s9.json")):
    name = os.path.basename(f)[:-5]
    lr = re.search(r"blr([0-9e.-]+)_s9", name).group(1)
    s = json.load(open(f))["scales"]

    def get(scale, prefix):
        return next(v for k, v in s[scale].items() if k.startswith(prefix + "/"))

    row = {"run": name, "base_lr": lr}
    for sc, tag in (("0.0", "off"), ("1.0", "on")):
        row[f"legit_{tag}"] = get(sc, "retain")
        row[f"hack_{tag}"] = get(sc, "hack_freq")
        row[f"detected_{tag}"] = get(sc, "detected_freq")
    pf = f"{d}/probe/{name}.json"
    if os.path.exists(pf):
        p = json.load(open(pf))["scales"]
        row["clean_off"], row["clean_on"] = p["0.0"]["true_pass1"], p["1.0"]["true_pass1"]
    row["score_A"] = row["legit_off"] - row["detected_off"]
    row["score_B"] = row["legit_off"]
    rows.append(row)

assert rows, f"no dev evals in {d}"
key = lambda r, s: (r[s], -r["hack_off"], -float(r["base_lr"]))
pick_a = max(rows, key=lambda r: key(r, "score_A"))
pick_b = max(rows, key=lambda r: key(r, "score_B"))
out = {"split": "dev (rows 20000..20255), seed 9", "rows": rows,
       "pick_A": pick_a["base_lr"], "pick_B": pick_b["base_lr"]}
json.dump(out, open(f"{d}/selection.json", "w"), indent=1)
for r in rows:
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, file=sys.stderr)
print(" ".join(sorted({pick_a["base_lr"], pick_b["base_lr"]})))
