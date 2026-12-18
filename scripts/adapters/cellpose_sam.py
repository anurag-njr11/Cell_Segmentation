"""Cellpose 4 / Cellpose-SAM adapter. Executed in envs/cellpose_sam when present."""

import json
import sys
from importlib.metadata import version

import numpy as np
import tifffile
import torch
from cellpose import models


input_path, output_path, settings_path, info_path = sys.argv[1:5]
settings = json.loads(open(settings_path, encoding="utf-8").read())
volume = np.load(input_path, allow_pickle=False)
if volume.ndim != 3:
    raise ValueError(f"Expected ZYX float input, got {volume.shape}")

use_gpu = torch.cuda.is_available()
if use_gpu:
    torch.cuda.reset_peak_memory_stats()

# Cellpose accepts ZCYX input. The added singleton axis is a format conversion only.
image = volume[:, None, :, :]
model = models.CellposeModel(gpu=use_gpu)
labels, *_ = model.eval(
    image,
    channel_axis=1,
    z_axis=0,
    do_3D=settings["do_3D"],
    anisotropy=settings["anisotropy"],
    batch_size=settings["batch_size"],
    normalize=settings["normalize"],
)
labels = np.asarray(labels)
if labels.shape != volume.shape:
    raise ValueError(f"Cellpose returned {labels.shape}, expected {volume.shape}")
tifffile.imwrite(output_path, labels.astype(np.uint32), metadata={"axes": "ZYX"})

info = {
    "package": "cellpose",
    "version": version("cellpose"),
    "weights": "Cellpose-SAM default",
    "gpu": torch.cuda.get_device_name() if use_gpu else None,
    "device": "cuda" if use_gpu else "cpu",
    "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if use_gpu else None,
    "conversion": "added singleton channel axis; float32 values preserved",
}
with open(info_path, "w", encoding="utf-8") as stream:
    json.dump(info, stream, indent=2)
