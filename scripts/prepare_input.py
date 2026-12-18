"""Create the frozen, shared ZYX input volume from the source TIFF."""

import argparse
import os
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage as ndi

from common import ANISO, PREP, ROOT, XY_UM, Z_UM, sha, write_json


SETTINGS = {
    "channel": 0,
    "crop_y_fraction": 0.5,
    "depth_gain_cap": 3.0,
    "depth_profile_percentile": 99,
    "depth_profile_smoothing_sigma_z": 2.0,
    "background_gaussian_sigma_xy_px": 40.0,
    "denoise_gaussian_sigma_xy_px": 1.0,
    "normalization_percentiles": [1.0, 99.8],
}


def load_zcyx(path: Path) -> np.ndarray:
    """Read a TIFF series using its declared axes and return a ZCYX array."""
    with tifffile.TiffFile(path) as tif:
        if not tif.series:
            raise ValueError(f"No image series found in {path}")
        series = tif.series[0]
        data = series.asarray()
        axes = list(series.axes.upper())

    if len(axes) != data.ndim:
        raise ValueError(f"TIFF axis metadata {''.join(axes)!r} does not match shape {data.shape}")
    # Drop singleton non-image dimensions (for example time=1), reject anything else.
    for index in reversed(range(len(axes))):
        if axes[index] not in "ZCYX":
            if data.shape[index] != 1:
                raise ValueError(f"Unsupported non-singleton TIFF axis {axes[index]} in shape {data.shape}")
            data = np.squeeze(data, axis=index)
            axes.pop(index)

    if "Y" not in axes or "X" not in axes:
        raise ValueError(f"Expected Y and X axes, got {''.join(axes)}")
    if "Z" not in axes:
        data = np.expand_dims(data, 0)
        axes.insert(0, "Z")
    if "C" not in axes:
        data = np.expand_dims(data, 1)
        axes.insert(1, "C")
    if len(set(axes)) != len(axes):
        raise ValueError(f"Duplicate TIFF axes are ambiguous: {''.join(axes)}")
    return np.transpose(data, [axes.index(axis) for axis in "ZCYX"])


def preprocess(raw: np.ndarray) -> np.ndarray:
    if raw.ndim != 4:
        raise ValueError(f"Expected a ZCYX volume, got shape {raw.shape}")
    if not 0 <= SETTINGS["channel"] < raw.shape[1]:
        raise ValueError(f"Channel {SETTINGS['channel']} is unavailable; input has {raw.shape[1]} channels")
    crop_stop = int(raw.shape[2] * SETTINGS["crop_y_fraction"])
    if crop_stop < 1:
        raise ValueError("The requested Y crop is empty")

    volume = np.ascontiguousarray(raw[:, SETTINGS["channel"], :crop_stop, :], dtype=np.float32)
    profile = np.percentile(volume, SETTINGS["depth_profile_percentile"], axis=(1, 2))
    profile = ndi.gaussian_filter1d(profile, SETTINGS["depth_profile_smoothing_sigma_z"])
    gain = np.clip(profile.max() / np.maximum(profile, 1e-6), 1.0, SETTINGS["depth_gain_cap"])
    volume *= gain[:, None, None]

    sigma = SETTINGS["background_gaussian_sigma_xy_px"]
    for z in range(volume.shape[0]):
        background = ndi.gaussian_filter(volume[z], sigma=sigma)
        np.maximum(volume[z] - background, 0, out=volume[z])

    denoise_xy = SETTINGS["denoise_gaussian_sigma_xy_px"]
    volume = ndi.gaussian_filter(volume, (denoise_xy / ANISO, denoise_xy, denoise_xy))
    low, high = np.percentile(volume, SETTINGS["normalization_percentiles"])
    if not np.isfinite(high) or high <= low:
        raise ValueError(f"Cannot normalize a constant or invalid image (percentiles: {low}, {high})")
    volume = np.clip((volume - low) / (high - low), 0, 1)
    return np.ascontiguousarray(volume, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tiff", nargs="?", type=Path, help="Source TIFF (defaults to the only TIFF in data/)")
    args = parser.parse_args()
    if args.tiff is None:
        candidates = sorted((ROOT / "data").glob("*.tif")) + sorted((ROOT / "data").glob("*.tiff"))
        if len(candidates) != 1:
            parser.error(f"Expected exactly one TIFF in data/, found {len(candidates)}; pass a path explicitly")
        source = candidates[0]
    else:
        source = args.tiff.expanduser().resolve()
    if not source.is_file():
        parser.error(f"TIFF does not exist: {source}")

    raw = load_zcyx(source)
    volume = preprocess(raw)
    PREP.mkdir(parents=True, exist_ok=True)
    input_path = PREP / "input.npy"
    temporary = input_path.with_name(input_path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, volume, allow_pickle=False)
    os.replace(temporary, input_path)

    array_hash = sha(volume.tobytes(order="C"))
    metadata = {
        "source_file": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else source.name,
        "source_sha256": sha(source.read_bytes()),
        "source_axes": "ZCYX",
        "source_shape": list(raw.shape),
        "shape": list(volume.shape),
        "dtype": "float32",
        "value_range": [float(volume.min()), float(volume.max())],
        "xy_um": XY_UM,
        "z_um": Z_UM,
        "anisotropy": ANISO,
        "crop": {"axis": "Y", "start": 0, "stop": int(raw.shape[2] * SETTINGS["crop_y_fraction"])},
        "preprocessing": SETTINGS,
        "sha256": array_hash,
    }
    write_json(PREP / "input_meta.json", metadata)
    Image.fromarray(np.round(volume[len(volume) // 2] * 255).astype(np.uint8)).save(PREP / "input_preview.png")
    print(f"Prepared {source.name}: {raw.shape} ZCYX -> {volume.shape} ZYX")
    print(f"Saved {input_path.relative_to(ROOT)} (SHA-256 {array_hash})")
    print(f"Preview: {(PREP / 'input_preview.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
