"""BDTA experimental loss: unit tests (module is opt-in, default off)."""
import pytest

torch = pytest.importorskip("torch")
from types import SimpleNamespace  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))

import bdta  # noqa: E402


def _make_memory(device, n=128, d=32, c=4, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    centres = torch.randn(c, d, generator=g)
    labels = torch.randint(0, c, (n,), generator=g)
    feats = centres[labels] + 0.1 * torch.randn(n, d, generator=g)
    logits = torch.zeros(n, c)
    logits[torch.arange(n), labels] = 10.0
    probs = torch.softmax(logits, 1)
    return SimpleNamespace(
        feature_memory=feats.to(device),
        prob_memory=probs.to(device),
        valid=torch.ones(n, dtype=torch.bool, device=device),
        reliability_memory=torch.full((n,), 0.9, device=device),
    ), labels, centres, feats


def test_bdta_positive_and_gradient():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    mem, labels, centres, _ = _make_memory(device)
    batch_labels = labels[:16]
    feats = (centres[batch_labels] + 0.15 * torch.randn(16, 32)).to(device)
    feats.requires_grad_(True)
    logits = torch.zeros(16, 4, device=device)
    logits[torch.arange(16, device=device), batch_labels.to(device)] = 10.0
    probs = torch.softmax(logits, 1)

    loss = bdta.compute_bdta_loss(feats, probs, mem, k=8)
    assert torch.isfinite(loss)
    assert float(loss) > 0.0
    loss.backward()
    assert feats.grad is not None
    assert float(feats.grad.abs().sum()) > 0.0


def test_bdta_boundary_samples_are_excluded():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    mem, *_ = _make_memory(device)
    feats = torch.randn(16, 32, device=device, requires_grad=True)
    uniform = torch.full((16, 4), 0.25, device=device)  # maximum entropy -> boundary
    loss = bdta.compute_bdta_loss(feats, uniform, mem, k=8)
    assert float(loss) == 0.0


def test_bdta_empty_memory_returns_zero():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    mem, *_ = _make_memory(device, n=8)
    mem.valid = torch.zeros(8, dtype=torch.bool, device=device)
    feats = torch.randn(4, 32, device=device, requires_grad=True)
    probs = torch.softmax(torch.randn(4, 4, device=device), 1)
    loss = bdta.compute_bdta_loss(feats, probs, mem, k=8)
    assert float(loss) == 0.0
