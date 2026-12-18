"""Cellpose 3 cyto3 adapter; keep it in a separate venv from Cellpose-SAM."""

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

model = models.Cellpose(gpu=use_gpu, model_type="cyto3")
labels, *_ = model.eval(
    volume,
    channels=[0, 0],
    channel_axis=None,
    z_axis=0,
    diameter=settings["diameter_px"],
    do_3D=settings["do_3D"],
    anisotropy=settings["anisotropy"],
    normalize=settings["normalize"],
)
labels = np.asarray(labels)
if labels.shape != volume.shape:
    raise ValueError(f"Cellpose 3 returned {labels.shape}, expected {volume.shape}")
tifffile.imwrite(output_path, labels.astype(np.uint32), metadata={"axes": "ZYX"})

info = {
    "package": "cellpose",
    "version": version("cellpose"),
    "weights": "cyto3",
    "gpu": torch.cuda.get_device_name() if use_gpu else None,
    "device": "cuda" if use_gpu else "cpu",
    "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if use_gpu else None,
    "conversion": "none; input kept as float32 ZYX",
}
with open(info_path, "w", encoding="utf-8") as stream:
    json.dump(info, stream, indent=2)
