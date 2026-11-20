"""Protocol guards: strict-evaluation contract regression tests.

These tests encode the rules that keep reported numbers reproducible and
label-free:
  * non-sliding evaluation refuses to run while adaptive smoothing is on;
  * prior calibration only allowed with --sliding (full-image prediction);
  * the optional adaptation loader (TENT/AdaBN) samples ALL valid pixels and
    never the ground-truth mask;
  * historical no-op switches are neutralised and recorded.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))


def _clean_env(**overrides):
    env = dict(os.environ)
    for k in ("TENT", "MARGIN_MATCH", "ADAPTIVE_SMOOTH"):
        env.pop(k, None)
    env.update(overrides)
    return env


def test_non_sliding_eval_is_refused(tmp_path):
    cmd = [
        sys.executable, "-u", str(ROOT / "scripts" / "final_eval_locked.py"),
        "--checkpoint", str(tmp_path / "ckpt.pt"),
        "--data-path", str(tmp_path),
        "--output", str(tmp_path / "out.json"),
        "--confirm-final-eval",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, env=_clean_env())
    assert res.returncode != 0
    assert "ADAPTIVE_SMOOTH" in (res.stdout + res.stderr)


def test_prior_calib_requires_sliding(tmp_path):
    cmd = [
        sys.executable, "-u", str(ROOT / "scripts" / "final_eval_locked.py"),
        "--checkpoint", str(tmp_path / "ckpt.pt"),
        "--data-path", str(tmp_path),
        "--output", str(tmp_path / "out.json"),
        "--prior-calib", "--confirm-final-eval",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True,
                         env=_clean_env(ADAPTIVE_SMOOTH="0"))
    assert res.returncode != 0
    assert "sliding" in (res.stdout + res.stderr)


def test_adaptation_loader_is_label_free():
    import numpy as np
    import trainer

    image = np.zeros((8, 8, 4), dtype=np.float32)
    image[..., 0] = 0.5
    image[2:5, 2:5, 0] = 0.0  # a few "invalid" pixels (all-zero spectra)

    args = argparse.Namespace(
        patch_size=3,
        eval_batch_size=16,
        num_workers=0,
        data_path="/nonexistent",
        target_name="synthetic",
        num_classes=2,
    )
    loader = trainer.build_target_adaptation_loader(args, image)
    ds = loader.dataset
    valid = int((np.linalg.norm(image, axis=-1) > 0).sum())
    assert len(ds.coordinates) == valid
    assert ds.labels is None


def test_noop_switches_are_neutralised_and_recorded():
    import trainer

    args = argparse.Namespace(
        ablation_id="full",
        use_guard=True,
        use_confusion_loss=True,
        use_view_score=True,
        use_spatial_reliability=True,
        use_time_score=False,
        use_feature_score=False,
        use_prat=True,
        # ablate_4rows monkeypatches trainer.apply_ablation_profile when imported;
        # provide the row config so both the wrapper and the original accept it.
        _ablate_cfg=dict(prat=1, pool="guided", fusion="bidirectional", rtml=1,
                         drse=1, proto=None, history=None),
    )
    args = trainer.apply_ablation_profile(args)
    assert args.use_guard is False
    assert args.use_confusion_loss is False
    assert args.use_view_score is False
    assert args.use_spatial_reliability is False
    recorded = getattr(args, "requested_noop_switches", {})
    assert recorded.get("use_guard") is True
    assert recorded.get("use_confusion_loss") is True


def test_eleven_active_loss_terms():
    from loss_families import FAMILY_MEMBERS

    members = [m for group in FAMILY_MEMBERS.values() for m in group]
    assert len(members) == 11
    assert len(set(members)) == 11
