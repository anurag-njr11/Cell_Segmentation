"""micro-SAM light-microscopy automatic instance segmentation adapter."""

import json
import sys
from importlib.metadata import version

import numpy as np
import tifffile
import torch
from micro_sam.v1.automatic_segmentation import (
    automatic_instance_segmentation,
    get_predictor_and_segmenter,
)


input_path, output_path, settings_path, info_path = sys.argv[1:5]
settings = json.loads(open(settings_path, encoding="utf-8").read())
volume = np.load(input_path, allow_pickle=False)
if volume.ndim != 3:
    raise ValueError(f"Expected ZYX float input, got {volume.shape}")

use_gpu = torch.cuda.is_available()
if use_gpu:
    torch.cuda.reset_peak_memory_stats()
device = "cuda" if use_gpu else "cpu"
predictor, segmenter = get_predictor_and_segmenter(
    model_type=settings["weights"],
    segmentation_mode="ais",
    device=device,
)
labels = automatic_instance_segmentation(
    predictor=predictor,
    segmenter=segmenter,
    input_path=volume,
    ndim=3,
    batch_size=settings["batch_size"],
    verbose=True,
)
labels = np.asarray(labels)
if labels.shape != volume.shape:
    raise ValueError(f"micro-SAM returned {labels.shape}, expected {volume.shape}")
tifffile.imwrite(output_path, labels.astype(np.uint32), metadata={"axes": "ZYX"})

info = {
    "package": "micro_sam",
    "version": version("micro_sam"),
    "weights": settings["weights"],
    "mode": "AIS (automatic instance segmentation), native 3D slice linking",
    "device": device,
    "gpu": torch.cuda.get_device_name() if use_gpu else None,
    "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if use_gpu else None,
    "conversion": "none; input kept as float32 ZYX",
}
with open(info_path, "w", encoding="utf-8") as stream:
    json.dump(info, stream, indent=2)
