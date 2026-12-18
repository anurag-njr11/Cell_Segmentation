"""Shared paths, hashes, atomic writers, and label cleanup for this project."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi


ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "prepared"
OUT = ROOT / "outputs"
SITE = ROOT / "site"
XY_UM = 0.1644
Z_UM = 0.96
ANISO = round(Z_UM / XY_UM, 2)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def write_tif(path, volume):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".partial" + path.suffix)
    tifffile.imwrite(tmp, np.asarray(volume, dtype=np.uint32), compression="zlib", metadata={"axes": "ZYX"})
    os.replace(tmp, path)


def count(labels) -> int:
    return int(np.count_nonzero(np.unique(labels) > 0))


def clean(labels, min_fraction=0.15):
    """Apply one shared 3D cleanup: fill holes, retain largest piece per ID, drop tiny IDs."""
    labels = np.asarray(labels)
    if labels.ndim != 3:
        raise ValueError(f"Expected ZYX labels, got shape {labels.shape}")
    ids, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    positive_indices = np.flatnonzero(ids > 0)
    if not len(positive_indices):
        return np.zeros(labels.shape, dtype=np.uint32)

    object_ids = ids[positive_indices]
    object_sizes = counts[positive_indices]
    min_size = max(10, float(min_fraction) * float(np.median(object_sizes)))
    mapping = np.zeros(len(ids), dtype=np.int32)
    mapping[positive_indices] = np.arange(1, len(object_ids) + 1, dtype=np.int32)
    compact = mapping[inverse].reshape(labels.shape)
    compact_ids = np.arange(1, len(object_ids) + 1, dtype=np.int32)
    objects = ndi.find_objects(compact)
    output = np.zeros(labels.shape, dtype=np.uint32)

    for compact_id, original_id in zip(compact_ids, object_ids):
        region = objects[int(compact_id) - 1]
        if region is None:
            continue
        mask = compact[region] == compact_id
        filled = ndi.binary_fill_holes(mask)
        components, n_components = ndi.label(filled)
        if n_components == 0:
            continue
        component_sizes = np.bincount(components.ravel())[1:]
        largest = int(np.argmax(component_sizes)) + 1
        keep = components == largest
        if int(keep.sum()) >= min_size:
            target = output[region]
            target[keep & (target == 0)] = np.uint32(original_id)
    return output
