"""Config-difference check: Patch 9 and Epoch 60 (everything else fixed), 2 seeds."""
import json
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "/root/autodl-tmp/v7clean"
PY = "/root/miniconda3/bin/python"
RES = "/root/autodl-tmp/cfg_results.jsonl"
LOG = "/root/autodl-tmp/cfg.log"
PAV = "/root/autodl-tmp/Test_1/PTMDA-Net_ReliabilityCore_Final_Standalone/Datasets/Pavia"
SEEDS = (1237, 1239)
CFGS = {"patch9": {"PATCH_SIZE_OVERRIDE": "9"}, "epoch60": {"EPOCHS_OVERRIDE": "60"}}
ENV = {"SLIDING_RADIUS": "0", "EVAL_TEMPERATURE": "1.0", "GUIDED_FILTER": "0",
       "MARGIN_MATCH": "0", "PAIR_BIAS": "0", "P2_ALPHA": "0", "MAJORITY_K": "0",
       "ADAPTIVE_SMOOTH": "1", "PSEUDO_MODE_OVERRIDE": "history", "TENT": "0",
       "DRSE_ALPHA_LOGIT": "-4.0"}


def log(m):
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def add(rec):
    with open(RES, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log("RESULT " + json.dumps(rec, ensure_ascii=False))


def done(key):
    return os.path.exists(RES) and any(json.loads(ln).get("key") == key
                                       for ln in open(RES, encoding="utf-8"))


def sh(cmd, extra, tag):
    env = os.environ.copy()
    env.update(ENV)
    env.update({k: str(v) for k, v in extra.items()})
    path = os.path.join("/root/autodl-tmp", f"cfg_{tag}.log")
    with open(path, "a", encoding="utf-8") as f:
        r = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"failed: {' '.join(cmd)} -> {path}")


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


def main():
    log("=== config check start ===")
    for name, env in CFGS.items():
        for s in SEEDS:
            key = f"{name}_s{s}"
            if done(key):
                continue
            tag = f"pavia_r11{name}_s{s}"
            run_dir = os.path.join(ROOT, "results_ablation_clean", "pavia", f"{tag}_seed{s}")
            ck = os.path.join(run_dir, "selected_model.pt")
            t0 = time.time()
            sh([PY, "-u", "ablate_4rows.py", "--dataset", "pavia", "--seed", str(s), "--gpu", "0",
                "--num_workers", "2", "--abl-drse", "1", "--abl-prat", "1", "--abl-pool", "guided",
                "--abl-fusion", "bidirectional", "--abl-rtml", "1", "--tag", tag], env, f"train_{key}")
            outc = os.path.join(run_dir, "adapt_cfg.json")
            sh([PY, "-u", "scripts/final_eval_locked.py", "--checkpoint", ck, "--data-path", PAV,
                "--output", outc, "--sliding", "--confirm-final-eval"], {}, f"base_{key}")
            d = json.load(open(outc, encoding="utf-8"))
            bo = find(d, ("OA", "oa", "overall_accuracy"))
            ba = find(d, ("AA", "aa", "average_accuracy"))
            seqout = os.path.join(run_dir, "seq_cfg.jsonl")
            sh([PY, "-u", "scripts/pavia_eval_seq.py", "--ckpt", ck, "--seed", str(s),
                "--spc", "180", "--out", seqout], {}, f"seq_{key}")
            seq = json.loads(open(seqout, encoding="utf-8").read().strip().splitlines()[-1])
            add({"key": key, "exp": name, "seed": s,
                 "train_min": round((time.time() - t0) / 60, 1),
                 "oa_base": bo, "aa_base": ba,
                 "oa_fusion": seq.get("oa"), "aa_fusion": seq.get("aa"),
                 "per_class_fusion": seq.get("per_class")})
    log("=== config check done ===")


if __name__ == "__main__":
    main()
