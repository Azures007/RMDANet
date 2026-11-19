from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import os

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
import scipy.io as sio


HOUSTON_CLASS_NAMES = [
    "grass healthy",
    "grass stressed",
    "trees",
    "water",
    "residential buildings",
    "non-residential buildings",
    "road",
]


_SPECTRAL_PCA_MEAN = None
_SPECTRAL_PCA_COMPONENTS = None


def set_spectral_pca(mean, components) -> None:
    global _SPECTRAL_PCA_MEAN, _SPECTRAL_PCA_COMPONENTS
    _SPECTRAL_PCA_MEAN = np.asarray(mean, dtype=np.float32)
    _SPECTRAL_PCA_COMPONENTS = np.asarray(components, dtype=np.float32)


def compute_spectral_pca(image: np.ndarray, num_components: int = 30,
                         max_pixels: int = 20000, seed: int = 0) -> None:
    """Unsupervised spectral PCA basis from the (unlabeled) target image."""
    flat = np.asarray(image, dtype=np.float32).reshape(-1, image.shape[-1])
    if flat.shape[0] > max_pixels:
        rng = np.random.default_rng(seed)
        flat = flat[rng.choice(flat.shape[0], max_pixels, replace=False)]
    mean = flat.mean(axis=0, keepdims=True)
    centered = flat - mean
    covariance = centered.T @ centered / max(1, centered.shape[0])
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1][: int(num_components)]
    components = eigenvectors[:, order].T
    set_spectral_pca(mean, components)
    print(f"[spectral-pca] basis from target image: {components.shape[0]}/{image.shape[-1]} components")


def _apply_spectral_pca(patch: np.ndarray) -> np.ndarray:
    if _SPECTRAL_PCA_COMPONENTS is None or _SPECTRAL_PCA_MEAN is None:
        return patch
    shape = patch.shape
    flat = patch.reshape(-1, shape[-1])
    projected = (flat - _SPECTRAL_PCA_MEAN) @ _SPECTRAL_PCA_COMPONENTS.T
    reconstructed = projected @ _SPECTRAL_PCA_COMPONENTS + _SPECTRAL_PCA_MEAN
    return reconstructed.reshape(shape).astype(np.float32)


_TARGET_FREQ_AMPLITUDE = None


def set_target_frequency(amplitude: np.ndarray) -> None:
    global _TARGET_FREQ_AMPLITUDE
    _TARGET_FREQ_AMPLITUDE = np.asarray(amplitude, dtype=np.float32)


def compute_target_frequency(image: np.ndarray, patch_size: int, samples: int = 200,
                             seed: int = 0) -> None:
    """Average 2D FFT amplitude of target patches (FDA reference)."""
    radius = patch_size // 2
    padded = np.pad(np.asarray(image, dtype=np.float32),
                    ((radius, radius), (radius, radius), (0, 0)), mode="symmetric")
    height, width = np.asarray(image).shape[:2]
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, height, size=min(samples, height * width))
    cols = rng.integers(0, width, size=rows.size)
    amplitude_total = None
    for row, col in zip(rows, cols):
        patch = padded[row:row + patch_size, col:col + patch_size]
        amplitude = np.abs(np.fft.fft2(patch, axes=(0, 1)))
        amplitude_total = amplitude if amplitude_total is None else amplitude_total + amplitude
    set_target_frequency(amplitude_total / max(1, rows.size))
    print(f"[fft-aug] target frequency reference: {amplitude_total.shape}")


def _apply_fft_style(patch: np.ndarray, beta: float = 0.5) -> np.ndarray:
    if _TARGET_FREQ_AMPLITUDE is None:
        return patch
    spectrum = np.fft.fft2(patch, axes=(0, 1))
    amplitude = np.abs(spectrum)
    phase = np.angle(spectrum)
    reference = _TARGET_FREQ_AMPLITUDE
    if reference.shape != amplitude.shape:
        return patch
    height, width, _ = amplitude.shape
    mask = np.zeros((height, width), dtype=bool)
    low = 2
    mask[max(0, height // 2 - low):height // 2 + low + 1,
         max(0, width // 2 - low):width // 2 + low + 1] = True
    new_amplitude = amplitude.copy()
    new_amplitude[mask] = (1.0 - beta) * amplitude[mask] + beta * reference[mask]
    styled = np.real(np.fft.ifft2(new_amplitude * np.exp(1j * phase), axes=(0, 1)))
    return styled.astype(np.float32)


_AE_W1 = None
_AE_B1 = None
_AE_LATENT = 0


def train_target_autoencoder(image: np.ndarray, latent: int = 32, samples: int = 8000,
                             steps: int = 600, lr: float = 1e-3, seed: int = 0):
    """Unsupervised target-domain spectral autoencoder; returns encoder params."""
    flat = np.asarray(image, dtype=np.float32).reshape(-1, image.shape[-1])
    rng = np.random.default_rng(seed + 555)
    if flat.shape[0] > samples:
        flat = flat[rng.choice(flat.shape[0], samples, replace=False)]
    mean = flat.mean(axis=0, keepdims=True)
    std = flat.std(axis=0, keepdims=True).clip(min=1e-5)
    x = torch.from_numpy((flat - mean) / std).float()
    torch.manual_seed(seed + 556)
    encoder = torch.nn.Linear(x.shape[1], latent)
    decoder = torch.nn.Linear(latent, x.shape[1])
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=lr)
    for _ in range(steps):
        code = torch.relu(encoder(x))
        reconstruction = decoder(code)
        loss = torch.nn.functional.mse_loss(reconstruction, x)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        w1 = encoder.weight.detach().cpu().numpy().astype(np.float32)
        b1 = encoder.bias.detach().cpu().numpy().astype(np.float32)
    set_pretrained_encoder(w1, b1, mean.astype(np.float32), std.astype(np.float32))
    print(f"[pretrain-fe] target spectral autoencoder: {w1.shape[0]}-d latent")
    return w1.shape[0]


def set_pretrained_encoder(w1, b1, mean=None, std=None) -> None:
    global _AE_W1, _AE_B1, _AE_LATENT
    _AE_W1 = np.asarray(w1, dtype=np.float32)
    _AE_B1 = np.asarray(b1, dtype=np.float32)
    _AE_LATENT = int(_AE_W1.shape[0])


def _apply_pretrained_features(patch: np.ndarray) -> np.ndarray:
    if _AE_W1 is None or _AE_B1 is None:
        return patch
    shape = patch.shape
    flat = patch.reshape(-1, shape[-1])
    latent = np.maximum(flat @ _AE_W1.T + _AE_B1, 0.0).astype(np.float32)
    latent = latent.reshape(shape[0], shape[1], _AE_LATENT)
    return np.concatenate([patch, latent], axis=-1)


@dataclass(frozen=True)
class SceneData:
    image: np.ndarray
    ground_truth: np.ndarray | None
    class_names: list[str]


def _load_mat(path: Path) -> dict:
    """Read a .mat written by MATLAB v7.2 (scipy) or v7.3/HDF5 (h5py)."""
    try:
        return {k: v for k, v in sio.loadmat(str(path)).items() if not k.startswith("__")}
    except (NotImplementedError, ValueError):
        pass
    with h5py.File(path, "r") as handle:
        return {k: np.asarray(handle[k][:]) for k in handle.keys()}


def _pick(mat: dict, names: tuple[str, ...], ndim: int):
    for key in names:
        value = mat.get(key)
        if isinstance(value, np.ndarray) and value.ndim == ndim:
            return value
    for value in mat.values():
        if isinstance(value, np.ndarray) and value.ndim == ndim:
            return value
    return None


def _read_mat_image(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing hyperspectral image: {path}")
    cube = _pick(_load_mat(path), ("ori_data", "data", "image", "HSI"), 3)
    if cube is None:
        raise KeyError(f"{path} contains no 3-D hyperspectral cube.")
    # The band axis is the shortest one.  Houston arrives as (48, 954, 210)
    # through h5py; Pavia arrives as (610, 340, 102) through scipy.  Both are
    # normalized to (height, width, bands) here.
    # 判断 layout：
    # - 若 shape[0] 同时小于 shape[1] 和 shape[2] → 认为是 [C, H, W]，转成 [H, W, C]
    # - 否则认为是 [H, W, C]，保持不变
    # 这样能同时兼容：Houston(48,954,210) / Pavia(610,340,102) / IndianPines(145,145,200) / Salinas(512,217,200)
    if cube.shape[0] < cube.shape[1] and cube.shape[0] < cube.shape[2]:
        cube = cube.transpose(1, 2, 0)
    return np.asarray(cube, dtype=np.float32)


def _read_mat_ground_truth(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing ground-truth map: {path}")
    label_map = _pick(_load_mat(path), ("map", "gt", "ground_truth", "label"), 2)
    if label_map is None:
        raise KeyError(f"{path} contains no 2-D ground-truth map.")
    return np.asarray(label_map, dtype=np.int64)


def _valid_pixel_mask(image: np.ndarray) -> np.ndarray:
    finite = np.isfinite(image).all(axis=-1)
    energy = np.linalg.norm(np.nan_to_num(image, copy=False), axis=-1)
    return finite & (energy > 0)


def robust_scene_normalize(image: np.ndarray, mode: str = "l2") -> np.ndarray:
    """Normalize each spectrum without scene-wise band standardization.

    Cross-scene Houston transfer is sensitive to the relative shape of the
    reflectance curve.  Per-band median/IQR normalization performed separately
    in the two scenes can rotate that shape and was observed to amplify the
    grass/tree and building/road confusion.  The self-contained recovery path
    therefore uses only finite-value cleanup, one global positive scale and
    per-pixel L2 normalization.  No labels are used.
    """
    image = np.asarray(image, dtype=np.float32).copy()
    image[~np.isfinite(image)] = 0.0
    valid = _valid_pixel_mask(image)
    if not valid.any():
        raise ValueError("The scene contains no finite non-zero spectra.")

    if mode == "median":
        # Divide by one scene-level scalar instead of the per-pixel norm, so
        # relative albedo survives.  Pavia's Bitumen / Bricks / BareSoil are
        # near-parallel in shape (cosine 0.98-1.00) and separable only by
        # magnitude; the median makes that magnitude comparable across scenes.
        norms = np.linalg.norm(image, axis=-1, keepdims=True)
        scale = float(np.median(norms[valid]))
        image = image / max(scale, 1e-6)
    else:
        global_scale = float(np.max(np.abs(image[valid])))
        if global_scale > 0.0:
            image /= global_scale
        norms = np.linalg.norm(image, axis=-1, keepdims=True)
        image = image / np.maximum(norms, 1e-6)
    image[~valid] = 0.0
    return np.asarray(image, dtype=np.float32)


def align_target_bands(
    source_image: np.ndarray,
    target_image: np.ndarray,
    strength: float = 0.35,
    scale_clip: float = 0.20,
    shift_clip: float = 0.08,
    renormalize: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """Mild label-free robust band alignment.

    The target cube is nudged toward source robust band statistics.  The bounded
    interpolation avoids erasing target-domain structure and is independent of
    target labels.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength == 0.0:
        return target_image.copy(), {
            "mean_abs_scale_delta": 0.0,
            "mean_abs_shift_delta": 0.0,
        }

    src_valid = _valid_pixel_mask(source_image)
    tgt_valid = _valid_pixel_mask(target_image)
    src = source_image[src_valid]
    tgt = target_image[tgt_valid]
    if src.size == 0 or tgt.size == 0:
        return target_image.copy(), {
            "mean_abs_scale_delta": 0.0,
            "mean_abs_shift_delta": 0.0,
        }

    src_median = np.median(src, axis=0)
    tgt_median = np.median(tgt, axis=0)
    src_iqr = np.percentile(src, 75.0, axis=0) - np.percentile(src, 25.0, axis=0)
    tgt_iqr = np.percentile(tgt, 75.0, axis=0) - np.percentile(tgt, 25.0, axis=0)
    src_iqr = np.maximum(src_iqr, 1e-4)
    tgt_iqr = np.maximum(tgt_iqr, 1e-4)

    raw_scale = src_iqr / tgt_iqr
    scale_delta = np.clip(raw_scale - 1.0, -scale_clip, scale_clip)
    shift_delta = np.clip(src_median - tgt_median, -shift_clip, shift_clip)
    scale = 1.0 + strength * scale_delta
    shift = strength * shift_delta

    aligned = target_image * scale.reshape(1, 1, -1) + shift.reshape(1, 1, -1)
    aligned[~tgt_valid] = 0.0
    if renormalize:
        norms = np.linalg.norm(aligned, axis=-1, keepdims=True)
        aligned = aligned / np.maximum(norms, 1e-6)
    aligned[~tgt_valid] = 0.0
    diagnostics = {
        "mean_abs_scale_delta": float(np.mean(np.abs(strength * scale_delta))),
        "mean_abs_shift_delta": float(np.mean(np.abs(strength * shift_delta))),
    }
    return np.asarray(aligned, dtype=np.float32), diagnostics


def load_source_scene(data_path: str | Path, name: str = "Houston13", num_classes: int = 7, normalize_mode: str = "l2") -> SceneData:
    root = Path(data_path)
    # WHU-Hi dataset support
    if name.lower() in ['longkou', 'honghu']:
        image = load_whu_image(str(root), name)
        ground_truth = load_whu_gt(str(root), name, num_classes)
        image = robust_scene_normalize(image, mode=normalize_mode)
        return SceneData(image=image, ground_truth=ground_truth, class_names=[f"Class{i}" for i in range(1, num_classes+1)])
    image = _read_mat_image(root / f"{name}.mat")
    ground_truth = _read_mat_ground_truth(root / f"{name}_{num_classes}gt.mat")
    if image.shape[:2] != ground_truth.shape:
        raise ValueError(
            f"Source image and label shapes differ: {image.shape[:2]} vs {ground_truth.shape}."
        )
    image = robust_scene_normalize(image, mode=normalize_mode)
    return SceneData(image=image, ground_truth=ground_truth, class_names=HOUSTON_CLASS_NAMES.copy())


def load_target_image_only(data_path: str | Path, name: str = "Houston18", normalize_mode: str = "l2") -> SceneData:
    root = Path(data_path)
    # WHU-Hi dataset support
    if name.lower() in ['longkou', 'honghu']:
        image = load_whu_image(str(root), name)
        image = robust_scene_normalize(image, mode=normalize_mode)
        return SceneData(image=image, ground_truth=None, class_names=[])
    image = robust_scene_normalize(_read_mat_image(root / f"{name}.mat"), mode=normalize_mode)
    return SceneData(image=image, ground_truth=None, class_names=HOUSTON_CLASS_NAMES.copy())


def load_target_ground_truth_only(data_path: str | Path, name: str = "Houston18", num_classes: int = 7) -> np.ndarray:
    # WHU-Hi dataset support
    if name.lower() in ['longkou', 'honghu']:
        return load_whu_gt(str(data_path), name, num_classes)
    return _read_mat_ground_truth(Path(data_path) / f"{name}_{num_classes}gt.mat")


def stratified_source_split(
    ground_truth: np.ndarray,
    train_ratio: float,
    seed: int,
    samples_per_class: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train = np.zeros_like(ground_truth, dtype=np.int64)
    validation = np.zeros_like(ground_truth, dtype=np.int64)
    classes = [int(c) for c in np.unique(ground_truth) if int(c) > 0]
    for class_id in classes:
        coordinates = np.argwhere(ground_truth == class_id)
        if os.environ.get("SOURCE_SPATIAL", "0").strip() == "1":
            _g = max(1, int(os.environ.get("SOURCE_SPATIAL_GRID", "4")))
            _h, _w = ground_truth.shape
            _bh = max(1, _h // _g)
            _bw = max(1, _w // _g)
            _bid = (coordinates[:, 0] // _bh) * _g + (coordinates[:, 1] // _bw)
            _order = []
            for _b in np.unique(_bid):
                _idx = np.where(_bid == _b)[0]
                rng.shuffle(_idx)
                _order.append(_idx)
            _picked, _ptr = [], [0] * len(_order)
            while len(_picked) < len(coordinates):
                _prog = False
                for _i in range(len(_order)):
                    if _ptr[_i] < len(_order[_i]):
                        _picked.append(_order[_i][_ptr[_i]])
                        _ptr[_i] += 1
                        _prog = True
                        if len(_picked) >= len(coordinates):
                            break
                if not _prog:
                    break
            coordinates = coordinates[np.array(_picked)]
        else:
            rng.shuffle(coordinates)
        if samples_per_class > 0:
            split = min(int(samples_per_class), max(len(coordinates) - 1, 0))
            split = max(split, 1) if len(coordinates) > 1 else len(coordinates)
        elif len(coordinates) <= 1:
            split = len(coordinates)
        else:
            split = int(round(len(coordinates) * train_ratio))
            split = min(max(split, 1), len(coordinates) - 1)
        train_coords = coordinates[:split]
        val_coords = coordinates[split:]
        if len(train_coords):
            train[train_coords[:, 0], train_coords[:, 1]] = class_id
        if len(val_coords):
            validation[val_coords[:, 0], val_coords[:, 1]] = class_id
    return train, validation


def budgeted_source_split(ground_truth: np.ndarray, total_budget_ratio: float,
                          seed: int, samples_per_class: int = 0,
                          train_fraction: float = 0.80) -> tuple[np.ndarray, np.ndarray]:
    """Only budgeted SOURCE labels can be used for fitting AND model selection.

    A ratio of 0.05 means at most 5% of source-labeled pixels per class in
    train+validation combined (rounding at most one pixel per class). Training
    and validation use disjoint SOURCE coordinates. All excluded pixels become
    unlabeled zeros and never reach either source loader.
    """
    if not 0 < train_fraction <= 1:
        raise ValueError("train_fraction must lie in (0,1]")
    if samples_per_class <= 0 and not 0 < total_budget_ratio <= 1:
        raise ValueError("total_budget_ratio must be in (0,1]")
    rng = np.random.default_rng(seed)
    train = np.zeros_like(ground_truth, dtype=np.int64)
    validation = np.zeros_like(ground_truth, dtype=np.int64)
    for class_id in [int(i) for i in np.unique(ground_truth) if i > 0]:
        coordinates = np.argwhere(ground_truth == class_id)
        rng.shuffle(coordinates)
        budget = min(len(coordinates), (samples_per_class if samples_per_class > 0
                         else max(1, int(round(len(coordinates)*total_budget_ratio)))))
        # Two distinct samples are needed for a source validation split.
        if budget < 2:
            raise ValueError(f"class {class_id}: source label budget {budget} is too small for "
                             "disjoint train+validation; increase budget")
        if train_fraction >= 1.0:
            # Literature-aligned protocol: the whole budget is used for training
            # and the source validation split is empty.
            ntrain = budget
        else:
            ntrain = min(budget - 1, max(1, round(budget * train_fraction)))
        a, b = coordinates[:ntrain], coordinates[ntrain:budget]
        train[a[:,0],a[:,1]] = class_id
        validation[b[:,0],b[:,1]] = class_id
    return train, validation


def spatially_stratified_subset(
    coordinates: np.ndarray,
    maximum: int,
    seed: int,
    grid_size: int = 30,
    stratified_fraction: float = 0.80,
) -> np.ndarray:
    if maximum <= 0 or len(coordinates) <= maximum:
        return np.arange(len(coordinates), dtype=np.int64)
    rng = np.random.default_rng(seed)
    coordinates = np.asarray(coordinates, dtype=np.int64)
    rows, cols = coordinates[:, 0], coordinates[:, 1]
    cell_rows = rows // max(1, grid_size)
    cell_cols = cols // max(1, grid_size)
    keys = cell_rows.astype(np.int64) * (cell_cols.max(initial=0) + 1) + cell_cols
    groups: dict[int, list[int]] = {}
    for index, key in enumerate(keys.tolist()):
        groups.setdefault(int(key), []).append(index)

    stratified_count = int(round(maximum * float(np.clip(stratified_fraction, 0.0, 1.0))))
    selected: list[int] = []
    non_empty = list(groups.values())
    rng.shuffle(non_empty)
    while len(selected) < stratified_count:
        progressed = False
        for group in non_empty:
            if not group:
                continue
            pick_pos = int(rng.integers(0, len(group)))
            selected.append(group.pop(pick_pos))
            progressed = True
            if len(selected) >= stratified_count:
                break
        if not progressed:
            break

    selected_set = set(selected)
    remaining = np.asarray([i for i in range(len(coordinates)) if i not in selected_set], dtype=np.int64)
    need = maximum - len(selected)
    if need > 0:
        extra = rng.choice(remaining, size=need, replace=False)
        selected.extend(int(i) for i in extra.tolist())
    selected = np.asarray(selected[:maximum], dtype=np.int64)
    selected.sort()
    return selected


def build_neighbor_ids(
    coordinates: np.ndarray,
    radius: int = 3,
    max_neighbors: int = 12,
) -> np.ndarray:
    coordinates = np.asarray(coordinates, dtype=np.int64)
    n = len(coordinates)
    neighbors = np.full((n, max_neighbors), -1, dtype=np.int64)
    if n == 0 or max_neighbors <= 0:
        return neighbors

    cell_size = max(1, radius)
    buckets: dict[tuple[int, int], list[int]] = {}
    for index, (row, col) in enumerate(coordinates.tolist()):
        buckets.setdefault((row // cell_size, col // cell_size), []).append(index)

    radius_sq = radius * radius
    for index, (row, col) in enumerate(coordinates.tolist()):
        cell = (row // cell_size, col // cell_size)
        candidates: list[tuple[int, int]] = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                for other in buckets.get((cell[0] + dr, cell[1] + dc), []):
                    if other == index:
                        continue
                    rr, cc = coordinates[other]
                    distance_sq = int((rr - row) ** 2 + (cc - col) ** 2)
                    if distance_sq <= radius_sq:
                        candidates.append((distance_sq, other))
        candidates.sort(key=lambda item: (item[0], item[1]))
        for slot, (_, other) in enumerate(candidates[:max_neighbors]):
            neighbors[index, slot] = other
    return neighbors


class PatchDataset(Dataset):
    def __init__(
        self,
        image: np.ndarray,
        coordinates: np.ndarray,
        patch_size: int,
        labels: np.ndarray | None = None,
        augment: bool = False,
    ) -> None:
        if patch_size % 2 != 1:
            raise ValueError("patch_size must be odd.")
        self.patch_size = int(patch_size)
        self.radius = self.patch_size // 2
        self.multiscale_sizes = ()
        extra_radius = self.radius
        if os.environ.get("MULTISCALE_PATCH", "").strip() == "1":
            raw = os.environ.get("MULTISCALE_SIZES", "5,7")
            self.multiscale_sizes = tuple(int(v) for v in raw.split(",") if v.strip())
            if self.multiscale_sizes:
                extra_radius = max(self.radius, max(self.multiscale_sizes) // 2)
        self.extra_radius = extra_radius
        self.ctx_on = os.environ.get("CTX_CH", "0").strip() == "1"
        self.ctx_win = int(os.environ.get("CTX_WIN", "15"))
        if self.ctx_on:
            self.extra_radius = max(self.extra_radius, self.ctx_win // 2)
        self._class_indices = {}
        if os.environ.get("MIXUP_AUG", "").strip() == "1" and labels is not None:
            for idx, lab in enumerate(labels):
                self._class_indices.setdefault(int(lab), []).append(int(idx))
        self.image = np.pad(
            np.asarray(image, dtype=np.float32),
            ((self.extra_radius, self.extra_radius), (self.extra_radius, self.extra_radius), (0, 0)),
            mode="symmetric",
        )
        self.coordinates = np.asarray(coordinates, dtype=np.int64)
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int64)
        self.augment = bool(augment)
        if self.labels is not None and len(self.labels) != len(self.coordinates):
            raise ValueError("labels and coordinates must have the same length.")

    def __len__(self) -> int:
        return len(self.coordinates)

    @staticmethod
    def _augment_patch(patch: np.ndarray) -> np.ndarray:
        if np.random.random() < 0.5:
            patch = np.flip(patch, axis=0)
        if np.random.random() < 0.5:
            patch = np.flip(patch, axis=1)
        if np.random.random() < 0.5:
            scale = np.random.uniform(0.92, 1.08)
            noise = np.random.normal(0.0, 0.015, size=patch.shape).astype(np.float32)
            patch = scale * patch + noise
        # Frequency-domain augmentation: simulate sensor/illumination variance
        if os.environ.get("FREQ_AUG_OFF", "0").strip() != "1" and np.random.random() < 0.4:
            patch = PatchDataset._frequency_augment(patch)
        if os.environ.get("FFT_AUG", "").strip() == "1" and np.random.random() < 0.7:
            patch = _apply_fft_style(patch, float(os.environ.get("FFT_AUG_BETA", "0.5")))
        return patch
    
    @staticmethod
    def _edge_enhance(patch: np.ndarray, gain: float) -> np.ndarray:
        """Unsharp masking: add a scaled high-frequency (edge) residual."""
        padded = np.pad(patch, ((1, 1), (1, 1), (0, 0)), mode="edge").astype(np.float32)
        horizontal = (padded[:-2] + 2.0 * padded[1:-1] + padded[2:]) * 0.25
        blurred = (horizontal[:, :-2] + 2.0 * horizontal[:, 1:-1] + horizontal[:, 2:]) * 0.25
        return (patch + float(gain) * (patch - blurred)).astype(np.float32)

    @staticmethod
    def _blur_patch(patch: np.ndarray) -> np.ndarray:
        padded = np.pad(patch, ((1, 1), (1, 1), (0, 0)), mode="edge").astype(np.float32)
        horizontal = (padded[:-2] + 2.0 * padded[1:-1] + padded[2:]) * 0.25
        return ((horizontal[:, :-2] + 2.0 * horizontal[:, 1:-1] + horizontal[:, 2:]) * 0.25).astype(np.float32)

    @staticmethod
    def _lowfreq_boost(patch: np.ndarray, low_k: int = 3, boost: float = 1.5) -> np.ndarray:
        """P6: amplify low-frequency (global structure) coefficients only."""
        spectrum = np.fft.fft2(patch, axes=(0, 1))
        shifted = np.fft.fftshift(spectrum, axes=(0, 1))
        height, width = patch.shape[0], patch.shape[1]
        cy, cx = height // 2, width // 2
        low = max(1, int(low_k))
        y0, y1 = max(0, cy - low), min(height, cy + low + 1)
        x0, x1 = max(0, cx - low), min(width, cx + low + 1)
        boosted = shifted.copy()
        boosted[y0:y1, x0:x1, :] = boosted[y0:y1, x0:x1, :] * float(boost)
        restored = np.fft.ifftshift(boosted, axes=(0, 1))
        out = np.real(np.fft.ifft2(restored, axes=(0, 1))).astype(np.float32)
        return np.clip(out, patch.min(), patch.max())

    @staticmethod
    def _frequency_augment(patch: np.ndarray) -> np.ndarray:
        """Fourier-domain perturbation for cross-scene robustness.
        
        Perturbs phase (sensor noise) and amplitude (radiometric response) in
        spectral dimension to synthesize domain-shifted samples without labels.
        """
        # patch shape: (H, W, C) where C is spectral bands
        H, W, C = patch.shape
        # Work on flattened spatial (H*W, C) for per-pixel spectrum FFT
        flat = patch.reshape(-1, C).astype(np.float32)
        
        # Real FFT along spectral axis (C dimension)
        spectrum_fft = np.fft.rfft(flat, axis=1)  # (H*W, C//2+1) complex
        
        # Phase perturbation: simulate sensor registration/calibration noise
        phase_noise_std = 0.08
        phase_noise = np.random.randn(*spectrum_fft.shape).astype(np.float32) * phase_noise_std
        magnitude = np.abs(spectrum_fft)
        phase = np.angle(spectrum_fft) + phase_noise
        spectrum_fft = magnitude * np.exp(1j * phase)
        
        # Amplitude perturbation: simulate radiometric response variance
        # Stronger at high freq (sensor-specific), weaker at low freq (physical)
        freq_count = spectrum_fft.shape[1]
        freq_weights = np.linspace(0.02, 0.10, freq_count).astype(np.float32)
        amp_noise = 1.0 + np.random.randn(*spectrum_fft.shape).astype(np.float32) * freq_weights[None, :]
        spectrum_fft = spectrum_fft * amp_noise
        
        # Inverse FFT back to spatial-spectral
        augmented_flat = np.fft.irfft(spectrum_fft, n=C, axis=1).real.astype(np.float32)
        augmented = augmented_flat.reshape(H, W, C)
        
        return augmented

    def __getitem__(self, index: int):
        row, col = self.coordinates[index]
        row += self.extra_radius
        col += self.extra_radius
        size = self.patch_size
        if self.multiscale_sizes:
            size = int(np.random.choice(self.multiscale_sizes))
        half = size // 2
        r0, r1 = row - half, row + half + 1
        c0, c1 = col - half, col + half + 1
        patch = np.asarray(self.image[r0:r1, c0:c1], dtype=np.float32)
        if size != self.patch_size:
            tensor = torch.from_numpy(patch.transpose(2, 0, 1))
            tensor = torch.nn.functional.interpolate(
                tensor.unsqueeze(0), size=(self.patch_size, self.patch_size),
                mode="bilinear", align_corners=False).squeeze(0)
            patch = tensor.numpy().transpose(1, 2, 0)
        if os.environ.get("CTX_DERIV", "0").strip() == "1":
            _d = np.diff(patch, axis=2)
            _rng = np.random.default_rng(0)
            _proj = _rng.standard_normal((_d.shape[2], 16)).astype(np.float32) / np.sqrt(_d.shape[2])
            _d16 = np.einsum('hwc,ck->hwk', _d, _proj).astype(np.float32)
            patch = np.concatenate([patch, _d16], axis=2)
        if self.ctx_on:
            _half = self.ctx_win // 2
            _rp = row - _half
            _cp = col - _half
            ctx_patch = np.asarray(self.image[_rp:_rp + self.ctx_win, _cp:_cp + self.ctx_win],
                                   dtype=np.float32)
            ctx_t = torch.from_numpy(ctx_patch.transpose(2, 0, 1)).unsqueeze(0)
            ctx_t = torch.nn.functional.avg_pool2d(ctx_t, kernel_size=2, stride=2)
            if ctx_t.shape[-1] != self.patch_size:
                ctx_t = torch.nn.functional.interpolate(ctx_t, size=(self.patch_size, self.patch_size),
                                                        mode="bilinear", align_corners=False)
            ctx_np = ctx_t.squeeze(0).numpy().transpose(1, 2, 0)
            patch = np.concatenate([patch, ctx_np], axis=2)
        if self.augment:
            patch = self._augment_patch(patch)
        if os.environ.get("EDGE_ENHANCE", "").strip() == "1":
            patch = self._edge_enhance(patch, float(os.environ.get("EDGE_GAIN", "0.3")))
        patch = _apply_spectral_pca(patch)
        patch = _apply_pretrained_features(patch)
        p6_boost = float(os.environ.get("P6_BOOST", "0"))
        if p6_boost > 0.0 and self.augment:
            classes_env = os.environ.get("P6_CLASSES", "").strip()
            weak = {int(x) for x in classes_env.split(",") if x.strip()}
            if weak:
                label_now = int(self.labels[index]) if self.labels is not None else -1
                apply_p6 = label_now in weak
            else:
                # C variant: no class selection at all (label-free, no target GT).
                apply_p6 = True
            if apply_p6 and np.random.random() < float(os.environ.get("P6_PROB", "0.4")):
                patch = self._lowfreq_boost(
                    patch, low_k=int(os.environ.get("P6_LOWK", "3")), boost=p6_boost)
        if self.augment and os.environ.get("MIXUP_AUG", "").strip() == "1":
            if np.random.random() < float(os.environ.get("MIXUP_PROB", "0.5")):
                patch = patch * (1.0 + np.random.uniform(-0.05, 0.05, size=(1, 1, patch.shape[2])).astype(np.float32))
                if np.random.random() < 0.3:
                    band = int(np.random.randint(patch.shape[2]))
                    patch[:, :, band] = 0.0
                if self.labels is not None and self._class_indices and np.random.random() < 0.5:
                    lab = int(self.labels[index])
                    pool = self._class_indices.get(lab, [])
                    if pool:
                        j = int(np.random.choice(pool))
                        row2, col2 = self.coordinates[j]
                        row2 += self.extra_radius; col2 += self.extra_radius
                        half = self.patch_size // 2
                        patch2 = np.asarray(self.image[row2 - half:row2 + half + 1,
                                                      col2 - half:col2 + half + 1], dtype=np.float32)
                        lam = float(np.random.beta(0.4, 0.4))
                        patch = lam * patch + (1.0 - lam) * patch2
                patch = np.clip(patch, -3.0, 3.0)
        if os.environ.get("FREQ_DUAL", "").strip() == "1":
            low = self._blur_patch(patch)
            high = patch - low
            patch = np.concatenate([low, high], axis=-1)
        patch = np.ascontiguousarray(patch.transpose(2, 0, 1), dtype=np.float32)
        tensor = torch.from_numpy(patch)
        if self.labels is None:
            return tensor, torch.tensor(index, dtype=torch.long)
        return tensor, torch.tensor(int(self.labels[index]), dtype=torch.long)


def coordinates_from_mask(mask: np.ndarray) -> np.ndarray:
    return np.argwhere(np.asarray(mask, dtype=bool)).astype(np.int64)


def labels_at_coordinates(ground_truth: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    coordinates = np.asarray(coordinates, dtype=np.int64)
    return ground_truth[coordinates[:, 0], coordinates[:, 1]].astype(np.int64)


# ========== WHU-Hi Dataset Support ==========

def load_whu_image(data_path: str, scene_name: str) -> np.ndarray:
    """Load WHU-Hi image (LongKou or HongHu).
    
    Returns: (H, W, C) float32 array, unnormalized reflectance.
    """
    scene_map = {
        'longkou': 'LongKou/longkou_image.npy',
        'honghu': 'HongHu/honghu_image.npy',
    }
    if scene_name.lower() not in scene_map:
        raise ValueError(f"Unknown WHU-Hi scene: {scene_name}. Choose 'longkou' or 'honghu'.")
    
    path = Path(data_path) / scene_map[scene_name.lower()]
    if not path.exists():
        raise FileNotFoundError(f"WHU-Hi image not found: {path}")
    
    image = np.load(path)
    return image.astype(np.float32)


def load_whu_gt(data_path: str, scene_name: str, num_classes: int) -> np.ndarray:
    """Load WHU-Hi ground truth.
    
    Args:
        num_classes: 9 (shared task) or 10 (LongKou full) or 23 (HongHu full)
    
    Returns: (H, W) int array, 0=background, 1-N=classes.
    """
    scene_map_9cls = {
        'longkou': 'LongKou/longkou_gt_9cls.npy',
        'honghu': 'HongHu/honghu_gt_9cls.npy',
    }
    scene_map_full = {
        'longkou': 'LongKou/longkou_gt.npy',
        'honghu': 'HongHu/honghu_gt.npy',
    }
    
    scene_name_lower = scene_name.lower()
    if num_classes == 9:
        gt_file = scene_map_9cls.get(scene_name_lower)
    else:
        gt_file = scene_map_full.get(scene_name_lower)
    
    if gt_file is None:
        raise ValueError(f"Unknown WHU-Hi scene: {scene_name}")
    
    path = Path(data_path) / gt_file
    if not path.exists():
        raise FileNotFoundError(f"WHU-Hi GT not found: {path}")
    
    gt = np.load(path)
    return gt.astype(np.int64)
