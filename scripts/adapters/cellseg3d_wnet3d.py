"""Headless CellSeg3D WNet3D inference adapter."""

import copy
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import tifffile
import torch
from napari_cellseg3d.config import ModelInfo, SlidingWindowConfig
from napari_cellseg3d.dev_scripts import remote_inference as cs3d


input_path, output_path, settings_path, info_path = sys.argv[1:5]
settings = json.loads(open(settings_path, encoding="utf-8").read())
volume = np.load(input_path, allow_pickle=False)
if volume.ndim != 3:
    raise ValueError(f"Expected ZYX float input, got {volume.shape}")

use_gpu = torch.cuda.is_available()
if use_gpu:
    torch.cuda.reset_peak_memory_stats()

config = copy.deepcopy(cs3d.CONFIG)
config.model_info = ModelInfo(name="WNet3D", num_classes=2)
config.device = "cuda" if use_gpu else "cpu"
config.layer = volume
config.keep_channel = settings["foreground_channel"]
config.keep_on_cpu = True
config.results_path = str(Path(output_path).parent / "cellseg3d_intermediate")
config.weights_config.use_pretrained = True
config.sliding_window_config = SlidingWindowConfig(
    settings["sliding_window_size"], settings["sliding_window_overlap"]
)

results = cs3d.inference_on_images(volume, config=config)
if not results:
    raise RuntimeError("CellSeg3D returned no inference result")
semantic = results[0].semantic_segmentation
if hasattr(semantic, "detach"):
    semantic = semantic.detach().cpu().numpy()
semantic = np.asarray(semantic)
foreground = semantic[settings["foreground_channel"]]
labels, _ = cs3d.post_processing(foreground, config=cs3d.PostProcessConfig())
labels = np.asarray(labels)
if labels.shape != volume.shape:
    raise ValueError(f"CellSeg3D returned {labels.shape}, expected {volume.shape}")
tifffile.imwrite(output_path, labels.astype(np.uint32), metadata={"axes": "ZYX"})

info = {
    "package": "napari-cellseg3d",
    "version": version("napari-cellseg3d"),
    "weights": "WNet3D pretrained",
    "device": config.device,
    "gpu": torch.cuda.get_device_name() if use_gpu else None,
    "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if use_gpu else None,
    "conversion": "none; model applies its documented internal intensity remapping",
    "postprocessing": "CellSeg3D default threshold and 3D Voronoi-Otsu instance conversion",
}
with open(info_path, "w", encoding="utf-8") as stream:
    json.dump(info, stream, indent=2)
