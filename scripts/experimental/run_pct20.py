"""20% per-class source sampling: train + strict eval + MS->S2 fusion (2 seeds)."""
import json
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "/root/autodl-tmp/v7clean"
PY = "/root/miniconda3/bin/python"
RES = "/root/autodl-tmp/pct_results.jsonl"
LOG = "/root/autodl-tmp/pct.log"
PAV = "/root/autodl-tmp/Test_1/PTMDA-Net_ReliabilityCore_Final_Standalone/Datasets/Pavia"
SEEDS = (1237, 1239)
PCT = 0.2
ENV = {"SLIDING_RADIUS": "0", "EVAL_TEMPERATURE": "1.0", "GUIDED_FILTER": "0",
       "MARGIN_MATCH": "0", "PAIR_BIAS": "0", "P2_ALPHA": "0", "MAJORITY_K": "0",
       "ADAPTIVE_SMOOTH": "1", "PSEUDO_MODE_OVERRIDE": "history", "TENT": "0",
       "DRSE_ALPHA_LOGIT": "-4.0", "SOURCE_PCT": str(PCT)}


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


def sh(cmd, extra=None, tag="s"):
    env = os.environ.copy()
    env.update(ENV)
    if extra:
        env.update({k: str(v) for k, v in extra.items()})
    path = os.path.join("/root/autodl-tmp", f"pct_{tag}.log")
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
    log("=== pct20 start ===")
    for s in SEEDS:
        key = f"pct20_s{s}"
        if done(key):
            continue
        tag = f"pavia_r7pct20_s{s}"
        run_dir = os.path.join(ROOT, "results_ablation_clean", "pavia", f"{tag}_seed{s}")
        ck = os.path.join(run_dir, "selected_model.pt")
        t0 = time.time()
        sh([PY, "-u", "ablate_4rows.py", "--dataset", "pavia", "--seed", str(s), "--gpu", "0",
            "--num_workers", "2", "--abl-drse", "1", "--abl-prat", "1", "--abl-pool", "guided",
            "--abl-fusion", "bidirectional", "--abl-rtml", "1", "--tag", tag], {"SOURCE_PCT": str(PCT)},
           f"train_s{s}")
        outc = os.path.join(run_dir, "adapt_pct.json")
        sh([PY, "-u", "scripts/final_eval_locked.py", "--checkpoint", ck, "--data-path", PAV,
            "--output", outc, "--sliding", "--confirm-final-eval"], None, f"base_s{s}")
        d = json.load(open(outc, encoding="utf-8"))
        base_oa = find(d, ("OA", "oa", "overall_accuracy"))
        base_aa = find(d, ("AA", "aa", "average_accuracy"))
        seqout = os.path.join(run_dir, "seq_pct.jsonl")
        sh([PY, "-u", "scripts/pavia_eval_seq.py", "--ckpt", ck, "--seed", str(s),
            "--spc", "180", "--pct", str(PCT), "--out", seqout], None, f"seq_s{s}")
        seq = json.loads(open(seqout, encoding="utf-8").read().strip().splitlines()[-1])
        add({"key": key, "exp": "pct20", "seed": s,
             "train_min": round((time.time() - t0) / 60, 1),
             "oa_base": base_oa, "aa_base": base_aa,
             "oa_fusion": seq.get("oa"), "aa_fusion": seq.get("aa"),
             "per_class_fusion": seq.get("per_class")})
    log("=== pct20 done ===")


if __name__ == "__main__":
    main()
