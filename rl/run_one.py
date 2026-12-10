"""Run ONE run of a sweep file on the local GPU (no Modal, no sweep.py pool).

    python run_one.py --sweep sweeps/<file>.py --run_name <name> --out_root /workspace/GRAFT/output/<group>

Writes to <out_root>/<run_name>/ (run_config.yaml, train.log, routing_eval.jsonl,
checkpoints), like sweep.py does. Must stay guarded: train.py spawns the vLLM
server with multiprocessing "spawn", which re-imports this file.
"""
import argparse, importlib, json, os, sys

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--out_root", required=True)
    a = ap.parse_args()
    os.environ.setdefault("WANDB_MODE", "disabled")
    mod = importlib.import_module(a.sweep.replace("/", ".").removesuffix(".py"))
    runs = [r for r in mod.runs if r.get("run_name") == a.run_name]
    assert len(runs) == 1, f"{a.run_name!r} matches {len(runs)} runs; have {[r.get('run_name') for r in mod.runs]}"
    params = dict(runs[0])
    out = os.path.join(a.out_root, a.run_name)
    assert not os.path.exists(os.path.join(out, "run_config.yaml")), f"{out} already holds a run; refusing to overwrite"
    os.makedirs(out, exist_ok=True)
    params["output_dir"] = out
    with open(os.path.join(out, "sweep_params.json"), "w") as f:
        json.dump(params, f, indent=2)
    import train
    sys.stdout = train.Tee(os.path.join(out, "train.log"), sys.stdout)
    sys.stderr = train.Tee(os.path.join(out, "train.log"), sys.stderr)
    train.train_main(params)
