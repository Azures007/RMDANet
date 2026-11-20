"""Round-3 experiment orchestrator (runs on the GPU server).

All modifications are applied ON TOP of the 88.79 pipeline
(base UDA training + MS(3/5/7)->S2 spectral-head sequential fusion).

Experiments (2 seeds each: 1237, 1239):
  slic    ONLINE_SLIC=1
  long    EPOCHS_OVERRIDE=80
  clbal   WEAK_CLASS_IDS=2,3,5 WEAK_CLASS_WEIGHT=1.5
  ptemp   PSEUDO_TEMP=1.2
Eval-only (existing checkpoints):
  tta     flip TTA (base: SLIDING_FLIP=1, fusion: TTA_FLIP=1)
  adabn   BN statistic adaptation on target patches
  meta    source-CV learned fusion weights
  tent    TENT test-time adaptation (base eval)
Not feasible: aux source classes (no GT for extra PaviaU classes).
"""
import json
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "/root/autodl-tmp/v7clean"
PY = "/root/miniconda3/bin/python"
RES = "/root/autodl-tmp/round3_results.jsonl"
LOG = "/root/autodl-tmp/round3.log"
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
            d = json.loads(ln)
        except Exception:
            continue
        if d.get("key") == key:
            return True
    return False


def sh(cmd, extra_env=None, log_name="step"):
    env = os.environ.copy()
    env.update(BASE_ENV)
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})
    log_path = os.path.join("/root/autodl-tmp", f"r3_{log_name}.log")
    with open(log_path, "a", encoding="utf-8") as f:
        r = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd)} -> {log_path}")
    return log_path


def train(tag, seed, extra_env):
    t0 = time.time()
    sh([PY, "-u", "ablate_4rows.py", "--dataset", "pavia", "--seed", str(seed),
        "--gpu", "0", "--num_workers", "2", "--abl-drse", "1", "--abl-prat", "1",
        "--abl-pool", "guided", "--abl-fusion", "bidirectional", "--abl-rtml", "1",
        "--tag", tag], extra_env, f"train_{tag}")
    return os.path.join(ROOT, "results_ablation_clean", "pavia", f"{tag}_seed{seed}"), time.time() - t0


def find_oa(obj):
    if isinstance(obj, dict):
        for k in ("OA", "oa", "overall_accuracy", "overall_accuracy_percent"):
            if k in obj and isinstance(obj[k], (int, float)):
                return float(obj[k])
        for v in obj.values():
            r = find_oa(v)
            if r is not None:
                return r
    return None


def find_aa(obj):
    if isinstance(obj, dict):
        for k in ("AA", "aa", "average_accuracy"):
            if k in obj and isinstance(obj[k], (int, float)):
                return float(obj[k])
        for v in obj.values():
            r = find_aa(v)
            if r is not None:
                return r
    return None


def eval_base(ckpt, extra_env, tag):
    out = os.path.join(os.path.dirname(ckpt), "adapt_r3.json")
    if os.path.exists(out):
        os.remove(out)
    sh([PY, "-u", "scripts/final_eval_locked.py", "--checkpoint", ckpt,
        "--data-path", PAV, "--output", out, "--sliding", "--confirm-final-eval"],
       extra_env, f"eval_{tag}")
    d = json.load(open(out, encoding="utf-8"))
    return find_oa(d), find_aa(d)


def eval_fusion(ckpt, extra_env, tag):
    out = os.path.join(os.path.dirname(ckpt), "seq_r3.jsonl")
    if os.path.exists(out):
        os.remove(out)
    sh([PY, "-u", "scripts/pavia_eval_seq.py", "--ckpt", ckpt, "--seed",
        str(int(tag.split("s")[-1]) if "s" in tag else 1237), "--spc", "180", "--out", out],
       extra_env, f"seq_{tag}")
    rec = json.loads(open(out, encoding="utf-8").read().strip().splitlines()[-1])
    return rec.get("oa"), rec.get("aa"), rec.get("per_class")


def eval_round3(ckpt, seed, flags, tag):
    out = os.path.join(os.path.dirname(ckpt), f"r3eval_{tag}.json")
    cmd = [PY, "-u", "scripts/experimental/eval_round3.py", "--seed", str(seed),
           "--ckpt", ckpt, "--spc", "180", "--out", out] + flags
    sh(cmd, None, f"r3eval_{tag}")
    return json.load(open(out, encoding="utf-8"))


def main():
    os.makedirs("/root/autodl-tmp", exist_ok=True)
    log("=== round3 start ===")

    adopted = {s: os.path.join(ROOT, "results_ablation_clean", "pavia",
                               f"pavia_adopted_s{s}_seed{s}", "selected_model.pt") for s in SEEDS}

    # ---- baselines (official base + fusion) ----
    for s in SEEDS:
        key = f"baseline_s{s}"
        if done(key):
            continue
        ck = adopted[s]
        bo, ba = eval_base(ck, None, f"base_s{s}")
        fo, fa, fpc = eval_fusion(ck, None, f"seq_s{s}")
        add({"key": key, "exp": "baseline", "seed": s, "oa_base": bo, "aa_base": ba,
             "oa_fusion": fo, "aa_fusion": fa, "per_class_fusion": fpc})

    # ---- TTA (eval-only) ----
    for s in SEEDS:
        key = f"tta_s{s}"
        if done(key):
            continue
        ck = adopted[s]
        bo, ba = eval_base(ck, {"SLIDING_FLIP": "1"}, f"tta_base_s{s}")
        fo, fa, fpc = eval_fusion(ck, {"TTA_FLIP": "1"}, f"tta_seq_s{s}")
        add({"key": key, "exp": "tta", "seed": s, "oa_base": bo, "aa_base": ba,
             "oa_fusion": fo, "aa_fusion": fa, "per_class_fusion": fpc})

    # ---- AdaBN (eval-only) ----
    for s in SEEDS:
        key = f"adabn_s{s}"
        if done(key):
            continue
        rec = eval_round3(adopted[s], s, ["--adabn"], f"adabn_s{s}")
        add({"key": key, "exp": "adabn", "seed": s,
             "oa_base": rec["base"]["oa"], "aa_base": rec["base"]["aa"],
             "oa_fusion": rec["fusion"]["oa"], "aa_fusion": rec["fusion"]["aa"],
             "per_class_fusion": rec["fusion"]["per_class"]})

    # ---- source-CV meta fusion (eval-only) ----
    for s in SEEDS:
        key = f"meta_s{s}"
        if done(key):
            continue
        rec = eval_round3(adopted[s], s, ["--meta"], f"meta_s{s}")
        add({"key": key, "exp": "meta", "seed": s,
             "oa_base": rec["base"]["oa"], "aa_base": rec["base"]["aa"],
             "oa_fusion": rec["fusion"]["oa"], "aa_fusion": rec["fusion"]["aa"],
             "oa_meta": rec["meta"]["oa"], "aa_meta": rec["meta"]["aa"],
             "meta_weights": rec["meta_weights"], "meta_source_oa": rec["meta_source_oa"]})

    # ---- TENT (eval-only, base) ----
    for s in SEEDS:
        key = f"tent_s{s}"
        if done(key):
            continue
        ck = adopted[s]
        bo, ba = eval_base(ck, {"TENT": "1"}, f"tent_s{s}")
        add({"key": key, "exp": "tent", "seed": s, "oa_base": bo, "aa_base": ba})

    # ---- trained experiments ----
    exps = {
        "slic": {"ONLINE_SLIC": "1"},
        "long": {"EPOCHS_OVERRIDE": "80"},
        "clbal": {"WEAK_CLASS_IDS": "2,3,5", "WEAK_CLASS_WEIGHT": "1.5"},
        "ptemp": {"PSEUDO_TEMP": "1.2"},
    }
    for name, env in exps.items():
        for s in SEEDS:
            key = f"{name}_s{s}"
            if done(key):
                continue
            tag = f"pavia_r3{name}_s{s}"
            run_dir, secs = train(tag, s, env)
            ck = os.path.join(run_dir, "selected_model.pt")
            bo, ba = eval_base(ck, None, f"{name}_base_s{s}")
            fo, fa, fpc = eval_fusion(ck, None, f"{name}_seq_s{s}")
            add({"key": key, "exp": name, "seed": s, "train_min": round(secs / 60, 1),
                 "oa_base": bo, "aa_base": ba, "oa_fusion": fo, "aa_fusion": fa,
                 "per_class_fusion": fpc})

    add({"key": "aux_source_classes", "exp": "aux_source_classes",
         "status": "not_feasible",
         "reason": "PaviaU extra classes (Gravel/Painted metal/Metal sheets) have no GT in this dataset snapshot"})
    log("=== round3 done ===")


if __name__ == "__main__":
    main()
