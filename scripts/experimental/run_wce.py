"""Weak-class CE (WEAK_CLASS_IDS=2,3,5 x1.5) on 3 extra seeds, paired with baseline.

Seeds: 1241, 1243, 1245. Each seed runs baseline and WCE, then strict base eval
and MS->S2 fusion eval. Results appended to /root/autodl-tmp/wce_results.jsonl.
"""
import json
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "/root/autodl-tmp/v7clean"
PY = "/root/miniconda3/bin/python"
RES = "/root/autodl-tmp/wce_results.jsonl"
LOG = "/root/autodl-tmp/wce.log"
PAV = "/root/autodl-tmp/Test_1/PTMDA-Net_ReliabilityCore_Final_Standalone/Datasets/Pavia"
SEEDS = (1241, 1243, 1245)
BASE_ENV = {
    "SLIDING_RADIUS": "0", "EVAL_TEMPERATURE": "1.0", "GUIDED_FILTER": "0",
    "MARGIN_MATCH": "0", "PAIR_BIAS": "0", "P2_ALPHA": "0", "MAJORITY_K": "0",
    "ADAPTIVE_SMOOTH": "1", "PSEUDO_MODE_OVERRIDE": "history", "TENT": "0",
    "DRSE_ALPHA_LOGIT": "-4.0",
}


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def add(rec):
    with open(RES, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log("RESULT " + json.dumps(rec, ensure_ascii=False))


def done(key):
    if not os.path.exists(RES):
        return False
    for ln in open(RES, encoding="utf-8"):
        try:
            if json.loads(ln).get("key") == key:
                return True
        except Exception:
            pass
    return False


def sh(cmd, extra_env=None, log_name="step"):
    env = os.environ.copy()
    env.update(BASE_ENV)
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})
    path = os.path.join("/root/autodl-tmp", f"wce_{log_name}.log")
    with open(path, "a", encoding="utf-8") as f:
        r = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd)} -> {path}")


def find(obj, keys):
    if isinstance(obj, dict):
        for k in keys:
            if k in obj and isinstance(obj[k], (int, float)):
                return float(obj[k])
        for v in obj.values():
            r = find(v, keys)
            if r is not None:
                return r
    return None


def eval_base(ckpt, tag):
    out = os.path.join(os.path.dirname(ckpt), "adapt_wce.json")
    if os.path.exists(out):
        os.remove(out)
    sh([PY, "-u", "scripts/final_eval_locked.py", "--checkpoint", ckpt, "--data-path", PAV,
        "--output", out, "--sliding", "--confirm-final-eval"], None, f"base_{tag}")
    d = json.load(open(out, encoding="utf-8"))
    return find(d, ("OA", "oa", "overall_accuracy")), find(d, ("AA", "aa", "average_accuracy"))


def eval_fusion(ckpt, seed, tag):
    out = os.path.join(os.path.dirname(ckpt), "seq_wce.jsonl")
    if os.path.exists(out):
        os.remove(out)
    sh([PY, "-u", "scripts/pavia_eval_seq.py", "--ckpt", ckpt, "--seed", str(seed),
        "--spc", "180", "--out", out], None, f"seq_{tag}")
    rec = json.loads(open(out, encoding="utf-8").read().strip().splitlines()[-1])
    return rec.get("oa"), rec.get("aa"), rec.get("per_class")


def main():
    log("=== wce extra seeds start ===")
    for seed in SEEDS:
        for name, env in (("baseline", {}),
                          ("wce", {"WEAK_CLASS_IDS": "2,3,5", "WEAK_CLASS_WEIGHT": "1.5"})):
            key = f"{name}_s{seed}"
            if done(key):
                continue
            tag = f"pavia_r2{name}_s{seed}"
            run_dir = os.path.join(ROOT, "results_ablation_clean", "pavia", f"{tag}_seed{seed}")
            ck = os.path.join(run_dir, "selected_model.pt")
            t0 = time.time()
            sh([PY, "-u", "ablate_4rows.py", "--dataset", "pavia", "--seed", str(seed),
                "--gpu", "0", "--num_workers", "2", "--abl-drse", "1", "--abl-prat", "1",
                "--abl-pool", "guided", "--abl-fusion", "bidirectional", "--abl-rtml", "1",
                "--tag", tag], env, f"train_{tag}")
            bo, ba = eval_base(ck, f"{name}_s{seed}")
            fo, fa, fpc = eval_fusion(ck, seed, f"{name}_s{seed}")
            add({"key": key, "exp": name, "seed": seed,
                 "train_min": round((time.time() - t0) / 60, 1),
                 "oa_base": bo, "aa_base": ba, "oa_fusion": fo, "aa_fusion": fa,
                 "per_class_fusion": fpc})
    log("=== wce extra seeds done ===")


if __name__ == "__main__":
    main()
