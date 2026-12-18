"""PlantSeg 2 headless prediction and graph-partition adapter."""

import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import requests
import tifffile
import torch
from scipy import ndimage as ndi
from plantseg import FILE_BEST_MODEL_PYTORCH, FILE_CONFIG_TRAIN_YAML, PATH_PLANTSEG_MODELS
from plantseg.functionals.prediction.prediction import unet_prediction
from plantseg.functionals.segmentation.segmentation import dt_watershed, gasp


input_path, output_path, settings_path, info_path = sys.argv[1:5]
settings = json.loads(open(settings_path, encoding="utf-8").read())
volume = np.load(input_path, allow_pickle=False)
if volume.ndim != 3:
    raise ValueError(f"Expected ZYX float input, got {volume.shape}")

use_gpu = torch.cuda.is_available()
device = "cuda" if use_gpu else "cpu"
if use_gpu:
    torch.cuda.reset_peak_memory_stats()


def ensure_model_files(model_name):
    model_dir = PATH_PLANTSEG_MODELS / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    assets = (
        (
            FILE_CONFIG_TRAIN_YAML,
            "https://zenodo.org/records/7805434/files/config_train.yml?download=1",
            "a5a9fda75bcc7441cdb34da978db74a0",
        ),
        (
            FILE_BEST_MODEL_PYTORCH,
            "https://zenodo.org/records/7805434/files/unet3d-arabidopsis-ovules-confocal-ds2x.pytorch?download=1",
            "7ad05a3d9000588fd924c4cbed794e89",
        ),
    )
    for filename, url, expected_md5 in assets:
        destination = model_dir / filename
        if destination.is_file() and hashlib.md5(destination.read_bytes()).hexdigest() == expected_md5:
            continue
        partial = destination.with_name(destination.name + ".partial")
        digest = hashlib.md5()
        print(f"Downloading PlantSeg model file {filename} from the official Zenodo record")
        try:
            with requests.get(url, stream=True, timeout=(30, 300)) as response:
                response.raise_for_status()
                with partial.open("wb") as stream:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            stream.write(chunk)
                            digest.update(chunk)
            if digest.hexdigest() != expected_md5:
                raise ValueError(f"Checksum mismatch for PlantSeg model file {filename}")
            partial.replace(destination)
        except Exception:
            partial.unlink(missing_ok=True)
            raise


ensure_model_files(settings["model"])

# PlantSeg's generic confocal model was trained at this physical voxel size.
# Rescale only the spatial sampling, then restore labels to the original grid.
target = np.asarray(settings["training_voxel_size_zyx_um"], dtype=np.float64)
source = np.asarray([0.96, 0.1644, 0.1644], dtype=np.float64)
scale = source / target
model_volume = ndi.zoom(volume, scale, order=1, mode="nearest", prefilter=False).astype(np.float32)
prediction = unet_prediction(
    raw=model_volume,
    input_layout="ZYX",
    model_name=settings["model"],
    model_id=None,
    patch=tuple(settings["prediction_patch_zyx"]),
    device=device,
    model_update=False,
)
prediction = np.asarray(prediction)
if prediction.ndim == 4:
    if prediction.shape[0] < 1:
        raise ValueError(f"PlantSeg returned no prediction channels: {prediction.shape}")
    boundary = prediction[0]
elif prediction.ndim == 3:
    boundary = prediction
else:
    raise ValueError(f"Unexpected PlantSeg probability-map shape: {prediction.shape}")

superpixels = dt_watershed(boundary)
labels = gasp(boundary, superpixels=superpixels)
labels = np.asarray(labels)
if labels.shape != volume.shape:
    labels = ndi.zoom(
        labels,
        tuple(target_shape / current for target_shape, current in zip(volume.shape, labels.shape)),
        order=0,
        mode="nearest",
        prefilter=False,
    )
    pad_width = tuple((0, max(0, size - current)) for size, current in zip(volume.shape, labels.shape))
    if any(after for _, after in pad_width):
        labels = np.pad(labels, pad_width, mode="edge")
    labels = labels[tuple(slice(0, size) for size in volume.shape)]
if labels.shape != volume.shape:
    raise ValueError(f"PlantSeg returned {labels.shape}, expected {volume.shape}")
tifffile.imwrite(output_path, labels.astype(np.uint32), metadata={"axes": "ZYX"})

info = {
    "package": "plant-seg",
    "version": version("plantseg"),
    "weights": settings["model"],
    "device": device,
    "gpu": torch.cuda.get_device_name() if use_gpu else None,
    "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if use_gpu else None,
    "conversion": "physical voxel-size rescale to PlantSeg model training spacing; restored to input grid after partitioning",
    "plantseg_rescale_zyx": [float(x) for x in scale],
    "partition": settings["partition"],
}
with open(info_path, "w", encoding="utf-8") as stream:
    json.dump(info, stream, indent=2)
