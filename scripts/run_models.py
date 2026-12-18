"""Run available model adapters in isolated local environments."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

from common import ANISO, OUT, PREP, ROOT, clean, count, read_json, sha, write_json, write_tif


MODELS = {
    "cellpose_sam": {
        "adapter": "cellpose_sam.py",
        "settings": {"weights": "Cellpose-SAM default", "do_3D": True, "anisotropy": ANISO,
                     "batch_size": 8, "normalize": False},
    },
    "cellpose_cyto3": {
        "adapter": "cellpose_cyto3.py",
        "settings": {"weights": "cyto3", "do_3D": True, "anisotropy": ANISO,
                     "diameter_px": 60, "normalize": False},
    },
    "cellseg3d_wnet3d": {
        "adapter": "cellseg3d_wnet3d.py",
        "settings": {"weights": "WNet3D pretrained", "foreground_channel": 1,
                     "sliding_window_size": 64, "sliding_window_overlap": 0.25},
    },
    "plantseg": {
        "adapter": "plantseg_adapter.py",
        "settings": {"model": "generic_confocal_3D_unet", "prediction_patch_zyx": [32, 128, 128],
                     "training_voxel_size_zyx_um": [0.235, 0.15, 0.15],
                     "partition": "GASP with distance-transform watershed superpixels"},
    },
    "microsam_vit_b_lm": {
        "adapter": "microsam_vit_b_lm.py",
        "settings": {"weights": "vit_b_lm", "mode": "AIS", "batch_size": 1},
    },
}


def python_for(model_id):
    if model_id == "plantseg":
        conda_python = ROOT / "envs" / "plantseg_conda" / "python.exe"
        if conda_python.is_file():
            return conda_python
    env = ROOT / "envs" / model_id
    candidate = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return candidate if candidate.is_file() else Path(sys.executable)


def input_hash():
    return read_json(PREP / "input_meta.json").get("sha256")


def adapter_path(model_id):
    filename = MODELS[model_id]["adapter"]
    return ROOT / "scripts" / "adapters" / filename if filename else None


def current_cache(model_id, ih):
    entry = MODELS[model_id]
    adapter = adapter_path(model_id)
    if adapter is None or not adapter.is_file():
        return False
    folder = OUT / model_id
    old = read_json(folder / "meta.json")
    settings_hash = sha(json.dumps(entry["settings"], sort_keys=True).encode())
    return (
        old.get("status") == "ok"
        and old.get("input_hash") == ih
        and old.get("settings_hash") == settings_hash
        and old.get("adapter_hash") == sha(adapter.read_bytes())
        and (folder / "labels.tif").is_file()
        and (folder / "labels_clean.tif").is_file()
    )


def list_models():
    ih = input_hash()
    for model_id, entry in MODELS.items():
        folder = OUT / model_id
        if entry["adapter"] is None or not adapter_path(model_id).is_file():
            status = "adapter pending"
        elif not ih:
            status = "input not prepared"
        elif current_cache(model_id, ih):
            status = "current"
        else:
            status = read_json(folder / "meta.json").get("status", "not run")
        print(f"{model_id:22} {status}")


def run_model(model_id, ih, force=False):
    entry = MODELS[model_id]
    folder = OUT / model_id
    folder.mkdir(parents=True, exist_ok=True)
    adapter = adapter_path(model_id)
    settings_hash = sha(json.dumps(entry["settings"], sort_keys=True).encode())
    if adapter is None or not adapter.is_file():
        message = "Adapter is not implemented yet; see README.md for the local model status."
        write_json(folder / "meta.json", {
            "model": model_id, "status": "unavailable", "reason": message,
            "input_hash": ih, "settings": entry["settings"], "settings_hash": settings_hash,
        })
        print(f"{model_id}: unavailable — {message}")
        return
    if current_cache(model_id, ih) and not force:
        print(f"{model_id}: cached, skipped")
        return

    settings_path = folder / "settings.json"
    write_json(settings_path, entry["settings"])
    write_json(folder / "meta.json", {
        "model": model_id, "status": "running", "reason": "Inference is in progress",
        "settings": entry["settings"], "settings_hash": settings_hash, "input_hash": ih,
        "adapter_hash": sha(adapter.read_bytes()), "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    partial_labels = folder / "labels.partial.tif"
    partial_info = folder / "info.partial.json"
    for path in (partial_labels, partial_info):
        path.unlink(missing_ok=True)

    started = time.time()
    print(f"Running {model_id} with {python_for(model_id)}")
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    if model_id == "plantseg":
        env["PLANTSEG_HOME"] = str(ROOT / "envs" / ".plantseg_home")
    with (folder / "run.log").open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            [str(python_for(model_id)), str(adapter), str(PREP / "input.npy"), str(partial_labels),
             str(settings_path), str(partial_info)],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env, check=False,
        )

    meta = {
        "model": model_id,
        "settings": entry["settings"],
        "settings_hash": settings_hash,
        "input_hash": ih,
        "adapter_hash": sha(adapter.read_bytes()),
        "seconds": round(time.time() - started, 2),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    info = read_json(partial_info)
    if completed.returncode == 0 and partial_labels.is_file():
        labels = tifffile.imread(partial_labels)
        expected_shape = tuple(np.load(PREP / "input.npy", mmap_mode="r").shape)
        if labels.shape != expected_shape:
            meta.update(status="failed", error=f"Adapter returned {labels.shape}; expected {expected_shape}")
        elif not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0):
            meta.update(status="failed", error=f"Adapter returned invalid label dtype {labels.dtype}")
        else:
            cleaned = clean(labels)
            write_tif(folder / "labels_clean.tif", cleaned)
            os.replace(partial_labels, folder / "labels.tif")
            meta.update(status="ok", cells_raw=count(labels), cells_clean=count(cleaned), **info)
    else:
        lines = (folder / "run.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()
        meta.update(status="failed", error=lines[-1] if lines else f"adapter exited with code {completed.returncode}")
    write_json(folder / "meta.json", meta)
    partial_labels.unlink(missing_ok=True)
    partial_info.unlink(missing_ok=True)
    print(f"{model_id}: {meta['status']} — {meta.get('cells_raw', meta.get('error', ''))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=MODELS, help="Run one model ID")
    parser.add_argument("--force", action="store_true", help="Recompute even when matching cached outputs exist")
    parser.add_argument("--list", action="store_true", help="Show model status without running")
    args = parser.parse_args()
    if args.list:
        list_models()
        return
    ih = input_hash()
    if not ih or not (PREP / "input.npy").is_file():
        parser.error("Prepared input is missing; run: python scripts/prepare_input.py")
    model_ids = [args.only] if args.only else list(MODELS)
    for model_id in model_ids:
        run_model(model_id, ih, force=args.force)


if __name__ == "__main__":
    main()
