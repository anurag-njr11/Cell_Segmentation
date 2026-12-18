# 3D cell segmentation comparison 

PPT link: https://canva.link/rsiwg7el5wm2hy5

This project prepares one shared 3D input, runs the available pretrained model adapters on your computer, and builds a static comparison site. The site opens directly from `site/index.html`; it needs no server or browser libraries.

## 1. Create the local project environment

Use Python 3.11 for compatibility with the model packages. The commands below use `uv` to create local environments; install it first with `python -m pip install uv` if needed. From PowerShell in this folder:

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-local.txt
```

The image stack is not included in this repository. Put exactly one `.tif` or `.tiff` file in `data/`, or pass its path explicitly.

## 2. Prepare the shared input

```powershell
.\.venv\Scripts\python.exe scripts\prepare_input.py
```

This reads TIFF axes from the file, selects channel 0, crops the top half of Y, applies the fixed preprocessing, and writes `prepared/input.npy`, `prepared/input_meta.json`, and `prepared/input_preview.png`. Review the preview before running models.

## 3. Install model environments and run

Each model can use an isolated interpreter at `envs/<model_id>/`. The orchestrator uses that interpreter when present and otherwise uses the active project interpreter.

Cellpose-SAM:

```powershell
uv venv --python 3.11 envs\cellpose_sam
uv pip install --python envs\cellpose_sam\Scripts\python.exe "cellpose>=4,<5"
.\.venv\Scripts\python.exe scripts\run_models.py --only cellpose_sam
```

Cellpose 3 (`cyto3`) uses a separate environment because its package version conflicts with Cellpose-SAM:

```powershell
uv venv --python 3.11 envs\cellpose_cyto3
uv pip install --python envs\cellpose_cyto3\Scripts\python.exe "cellpose==3.1.1.1"
.\.venv\Scripts\python.exe scripts\run_models.py --only cellpose_cyto3
```

CellSeg3D WNet3D:

```powershell
uv venv --python 3.11 envs\cellseg3d_wnet3d
uv pip install --python envs\cellseg3d_wnet3d\Scripts\python.exe "napari-cellseg3d==0.2.4"
.\.venv\Scripts\python.exe scripts\run_models.py --only cellseg3d_wnet3d
```

PlantSeg uses a separate Conda environment on Windows. The commands below keep Micromamba and its package cache inside this project:

```powershell
New-Item -ItemType Directory -Force -Path envs\micromamba-win64 | Out-Null
Invoke-WebRequest -Uri https://micro.mamba.pm/api/micromamba/win-64/latest -OutFile envs\micromamba-win64.tar.bz2
tar -xf envs\micromamba-win64.tar.bz2 -C envs\micromamba-win64
$projectDrive = [System.IO.Path]::GetPathRoot((Get-Location).Path)
$mambaRoot = Join-Path $projectDrive 'mamba_root'
$env:CONDA_PKGS_DIRS = Join-Path $mambaRoot 'pkgs'
envs\micromamba-win64\Library\bin\micromamba.exe create -y -r $mambaRoot -p envs\plantseg_conda -c pytorch -c nvidia -c conda-forge python=3.11 pytorch pytorch-cuda=12.1 plant-seg=2.0.0rc14
.\.venv\Scripts\python.exe scripts\run_models.py --only plantseg
```

micro-SAM:

```powershell
uv venv --python 3.11 envs\microsam_vit_b_lm
uv pip install --python envs\microsam_vit_b_lm\Scripts\python.exe micro_sam
.\.venv\Scripts\python.exe scripts\run_models.py --only microsam_vit_b_lm
```

PyTorch uses CUDA automatically when a compatible CUDA build and NVIDIA driver are available; otherwise Cellpose can fall back to CPU, which will be slower. See the [PyTorch installation selector](https://pytorch.org/get-started/locally/) to choose a compatible Windows build. The first model run may download pretrained weights into the local package cache.

Useful commands:

```powershell
.\.venv\Scripts\python.exe scripts\run_models.py --list
.\.venv\Scripts\python.exe scripts\run_models.py
.\.venv\Scripts\python.exe scripts\run_models.py --only cellpose_sam --force
```

The model environments are independent because their PyTorch and image-analysis dependencies differ. Missing packages or model-specific failures are written to each model's `run.log` and `meta.json`; other models can still run.

## 4. Build and view the site

```powershell
.\.venv\Scripts\python.exe scripts\build_site.py
```

Open `site/index.html` in a browser. Generated images and data are stored under `site/`; the website runs locally from the folder and does not need internet access. Add presenter observations in `notes.md` using headings such as `## cellpose_sam`.

## Outputs and fairness

Each successful model writes `labels.tif`, `labels_clean.tif`, `meta.json`, and `run.log` under `outputs/<model_id>/`. A matching input, settings, and adapter hash lets the next run reuse cached results. Raw labels are shown by default; the same cleanup is applied to every model. Counts and descriptive statistics are not accuracy scores because this image has no ground-truth labels.
