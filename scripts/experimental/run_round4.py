"""Round-4 orchestrator: 8 candidate improvements on top of the 88.79 pipeline.

Trained candidates (2 seeds each):
  quota         PSEUDO_MIN_PER_CLASS=50
  hp_pseudo     LAMBDA_PSEUDO=0.55
  hp_cca        LAMBDA_CCA=0.35
  refine        REFINE_EPOCHS=2
  curriculum    PSEUDO_CURRICULUM=1
  source_clean  SOURCE_CLEAN=1 (5-NN label cleaning inside the 180/class budget)
Eval-only candidates (2 seeds):
  heads / denoise / shot   (eval_round4.py, one run per seed)
"""
import json
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "/root/autodl-tmp/v7clean"
PY = "/root/miniconda3/bin/python"
RES = "/root/autodl-tmp/round4_results.jsonl"
LOG = "/root/autodl-tmp/round4.log"
PAV = "/root/autodl-tmp/Test_1/PTMDA-Net_ReliabilityCore_Final_Standalone/Datasets/Pavia"
SEEDS = (1237, 1239)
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
    path = os.path.join("/root/autodl-tmp", f"r4_{log_name}.log")
    with open(path, "a", encoding="utf-8") as f:
        r = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"failed ({r.returncode}): {' '.join(cmd)} -> {path}")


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
    out = os.path.join(os.path.dirname(ckpt), "adapt_r4.json")
    if os.path.exists(out):
        os.remove(out)
    sh([PY, "-u", "scripts/final_eval_locked.py", "--checkpoint", ckpt, "--data-path", PAV,
        "--output", out, "--sliding", "--confirm-final-eval"], None, f"base_{tag}")
    d = json.load(open(out, encoding="utf-8"))
    return find(d, ("OA", "oa", "overall_accuracy")), find(d, ("AA", "aa", "average_accuracy"))


def eval_fusion(ckpt, seed, tag):
    out = os.path.join(os.path.dirname(ckpt), "seq_r4.jsonl")
    if os.path.exists(out):
        os.remove(out)
    sh([PY, "-u", "scripts/pavia_eval_seq.py", "--ckpt", ckpt, "--seed", str(seed),
        "--spc", "180", "--out", out], None, f"seq_{tag}")
    rec = json.loads(open(out, encoding="utf-8").read().strip().splitlines()[-1])
    return rec.get("oa"), rec.get("aa"), rec.get("per_class")


def main():
    log("=== round4 start ===")
    adopted = {s: os.path.join(ROOT, "results_ablation_clean", "pavia",
                               f"pavia_adopted_s{s}_seed{s}", "selected_model.pt") for s in SEEDS}

    # baseline values already measured in round3 (reuse if present)
    baselines = {}
    if os.path.exists("/root/autodl-tmp/round3_results.jsonl"):
        for ln in open("/root/autodl-tmp/round3_results.jsonl", encoding="utf-8"):
            d = json.loads(ln)
            if d.get("exp") == "baseline":
                baselines[d["seed"]] = (d["oa_base"], d["oa_fusion"])
    for s in SEEDS:
        baselines.setdefault(s, (None, None))

    # ---- eval-only candidates ----
    for s in SEEDS:
        key = f"evalonly_s{s}"
        if done(key):
            continue
        out = os.path.join(os.path.dirname(adopted[s]), "r4_eval.json")
        if os.path.exists(out):
            os.remove(out)
        t0 = time.time()
        sh([PY, "-u", "scripts/experimental/eval_round4.py", "--seed", str(s),
            "--ckpt", adopted[s], "--spc", "180", "--out", out,
            "--heads", "--denoise", "--shot"], None, f"evalonly_s{s}")
        d = json.load(open(out, encoding="utf-8"))
        add({"key": key, "exp": "evalonly", "seed": s, "minutes": round((time.time() - t0) / 60, 1),
             "baseline_base": baselines[s][0], "baseline_fusion": baselines[s][1],
             "heads_only": d.get("heads_only"), "base_heads": d.get("base+heads_eta0.3"),
             "seq_heads_02": d.get("seq+heads_eta0.2"), "seq_heads_03": d.get("seq+heads_eta0.3"),
             "denoise_fusion": d.get("denoise_fusion"),
             "shot_base": d.get("shot_base"), "shot_fusion": d.get("shot+fusion")})

    # ---- trained candidates ----
    exps = {
        "quota": {"PSEUDO_MIN_PER_CLASS": "50"},
        "hp_pseudo": {"LAMBDA_PSEUDO": "0.55"},
        "hp_cca": {"LAMBDA_CCA": "0.35"},
        "refine": {"REFINE_EPOCHS": "2"},
        "curriculum": {"PSEUDO_CURRICULUM": "1"},
        "source_clean": {"SOURCE_CLEAN": "1"},
    }
    for name, env in exps.items():
        for s in SEEDS:
            key = f"{name}_s{s}"
            if done(key):
                continue
            tag = f"pavia_r4{name}_s{s}"
            run_dir = os.path.join(ROOT, "results_ablation_clean", "pavia", f"{tag}_seed{s}")
            ck = os.path.join(run_dir, "selected_model.pt")
            t0 = time.time()
            sh([PY, "-u", "ablate_4rows.py", "--dataset", "pavia", "--seed", str(s),
                "--gpu", "0", "--num_workers", "2", "--abl-drse", "1", "--abl-prat", "1",
                "--abl-pool", "guided", "--abl-fusion", "bidirectional", "--abl-rtml", "1",
                "--tag", tag], env, f"train_{tag}")
            bo, ba = eval_base(ck, f"{name}_s{s}")
            fo, fa, fpc = eval_fusion(ck, s, f"{name}_s{s}")
            add({"key": key, "exp": name, "seed": s,
                 "train_min": round((time.time() - t0) / 60, 1),
                 "oa_base": bo, "aa_base": ba, "oa_fusion": fo, "aa_fusion": fa,
                 "per_class_fusion": fpc,
                 "baseline_base": baselines[s][0], "baseline_fusion": baselines[s][1]})
    log("=== round4 done ===")


if __name__ == "__main__":
    main()
