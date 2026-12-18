import re, json, numpy as np, tifffile, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image
from scipy import ndimage as ndi
from skimage import measure
from skimage.segmentation import find_boundaries
from common import *

INFO = {  # id: (name, what it is, how it does 3D, trained on, expected fit, source)
 "cellpose_sam": ("Cellpose-SAM",
   "Cellpose's flow-field method on a Segment Anything (SAM) transformer encoder.",
   "Segments 2D slices in XY, XZ and YZ and averages the flows into one 3D field.",
   "Public 2D cell and nucleus sets: Cellpose, Omnipose, TissueNet, LiveCell, YeaZ, DeepBacs, NeurIPS 2022 and histology nuclei.",
   "Generalist for many cell types; a strong candidate for ring-shaped cells.",
   "https://github.com/mouseland/cellpose"),
 "cellpose_cyto3": ("Cellpose 3 (cyto3)",
   "The previous Cellpose generation: a U-Net that predicts flow fields.",
   "Same XY/XZ/YZ averaging as Cellpose-SAM; needs a cell diameter (set to 60 px, about 10 um).",
   "A mix of 2D cytoplasm datasets (verify exact list in the Cellpose 3 paper).",
   "Older baseline: shows what the SAM encoder changes.",
   "https://github.com/mouseland/cellpose"),
 "cellseg3d_wnet3d": ("CellSeg3D (WNet3D)",
   "Self-supervised 3D U-Net, trained without human labels.",
   "Native 3D: works on 3D patches, then splits the foreground into objects (Voronoi-Otsu).",
   "Light-sheet (mesoSPIM) scans of cleared mouse brain; bright neuron nuclei.",
   "Domain mismatch: built for bright nuclei, our cells are dim rings.",
   "https://github.com/AdaptiveMotorControlLab/CellSeg3D"),
 "plantseg": ("PlantSeg",
   "3D U-Net that predicts cell boundaries, then a graph partitioning step (GASP) cuts them into cells.",
   "Native 3D. The volume is first rescaled to the model's training voxel size (0.235 x 0.15 x 0.15 um).",
   "Arabidopsis ovules imaged by confocal microscopy (generic confocal model).",
   "Built for membrane-outlined cells like ours, but trained on plant tissue.",
   "https://github.com/kreshuklab/plant-seg"),
 "microsam_vit_b_lm": ("micro-SAM (vit_b_lm)",
   "Segment Anything fine-tuned for light microscopy, run in automatic mode (no prompts).",
   "Segments each 2D slice, then links the slices into 3D objects (verify in micro-SAM docs).",
   "LIVECell, DeepBacs, TissueNet, PlantSeg roots, DSB nuclei, NeurIPS CellSeg, Cell Tracking Challenge (verify).",
   "Microscopy generalist.",
   "https://github.com/computational-cell-analytics/micro-sam")}
MIN_CELL_UM3 = 10  # objects smaller than this are specks, not cells (a whole cell here is several hundred um3)
BG_FRACTION = 0.25  # one object covering more than this share of the volume is background, not a cell (same rule for every model)
WNET_THRESHOLD = 0.4  # CellSeg3D PostProcessConfig default, the step before it deletes objects over 500 voxels
VIEWS = {"oblique": (38, -58), "top": (90, -90), "side": (0, -90)}
IMG = SITE/"images"; IMG.mkdir(parents=True, exist_ok=True)
vol = np.load(PREP/"input.npy"); meta = read_json(PREP/"input_meta.json")
Z, Y, X = vol.shape; S = 4; sz = ANISO/S
LUT = (plt.cm.hsv((np.arange(4096)*0.61803) % 1)[:, :3]*255).astype(np.uint8)

def render(name, mask=None):
    fig = plt.figure(figsize=(8, 5), facecolor="black"); ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    ax.set_facecolor("black")
    if mask is None:
        v = vol[:, ::S, ::S]; p = np.argwhere(v > np.percentile(v, 93))
        ax.scatter(p[:, 2], p[:, 1], p[:, 0]*sz, c=v[tuple(p.T)], cmap="gray", s=4, alpha=.5, linewidths=0)
    else:
        source = mask[:, ::S, ::S]
        ids, inverse = np.unique(source, return_inverse=True)
        compact_to_source = ids[ids > 0]
        mapping = np.zeros(len(ids), dtype=np.int32)
        mapping[ids > 0] = np.arange(1, len(compact_to_source) + 1, dtype=np.int32)
        compact = mapping[inverse].reshape(source.shape)
        m = compact
        light = np.array([.4, -.5, .75]); polys, cols = [], []
        for lab, sl in enumerate(ndi.find_objects(m), 1):
            if sl is None: continue
            o = np.pad(m[sl] == lab, 1)
            if o.sum() < 8: continue
            vt, f, _, _ = measure.marching_cubes(o.astype(np.uint8), .5, spacing=(sz, 1, 1))
            vt += [(sl[0].start-1)*sz, sl[1].start-1, sl[2].start-1]
            tri = vt[f][:, :, ::-1]
            n = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True)+1e-9
            source_lab = compact_to_source[lab - 1]
            polys.append(tri); cols.append((.45+.55*np.abs(n@light))[:, None]*LUT[int(source_lab) % 4096]/255)
        if polys: ax.add_collection3d(Poly3DCollection(np.concatenate(polys), facecolors=np.clip(np.concatenate(cols), 0, 1), linewidths=0))
    ax.set_xlim(0, X/S); ax.set_ylim(Y/S, 0); ax.set_zlim(0, Z*sz); ax.set_box_aspect((X, Y, Z*ANISO), zoom=1.3); ax.set_axis_off()
    for view, (el, az) in VIEWS.items():
        ax.view_init(el, az); fig.savefig(IMG/f"{name}_{view}.png", dpi=110, facecolor="black")
    plt.close(fig)

def stats(m, secs, gpu):
    ids, inverse, counts = np.unique(m, return_inverse=True, return_counts=True)
    indices = np.flatnonzero(ids > 0)
    n = len(indices)
    if not n: return dict(n=0, median=0, iqr="-", border=0, crop=0, thin=0, split=0, secs=secs, gpu=gpu)
    mapping = np.zeros(len(ids), dtype=np.int32)
    mapping[indices] = np.arange(1, n + 1, dtype=np.int32)
    compact = mapping[inverse].reshape(m.shape)
    objects = ndi.find_objects(compact)
    sl = [objects[i] for i in range(n)]
    um3 = counts[indices] * XY_UM**2 * Z_UM; q = np.percentile(um3, [25, 50, 75])
    pct = lambda f: round(100*sum(map(f, sl))/n, 1)
    split = sum(ndi.label(compact[region] == i + 1)[1] > 1 for i, region in enumerate(sl))
    f = lambda v: round(float(v), 1) if q[2] < 10 else round(float(v))  # keep a decimal for tiny objects so they don't read as 0
    return dict(n=n, n10=int((um3 >= MIN_CELL_UM3).sum()), median=f(q[1]), iqr=f"{f(q[0])}–{f(q[2])}",
        border=pct(lambda s: s[0].start == 0 or s[0].stop == Z or s[1].start == 0 or s[2].start == 0 or s[2].stop == X),
        crop=pct(lambda s: s[1].stop == Y), thin=pct(lambda s: s[0].stop-s[0].start < 3),
        split=round(100*split/n, 1), cover=round(100*float((m > 0).mean()), 1), secs=secs, gpu=gpu)

LBL = SITE/"labels"; LBL.mkdir(exist_ok=True)
def write_lookup(name, lab):
    """Per-slice run-length labels + per-cell [um3, zmin, zmax], so the page can show the ID under the cursor."""
    ids, n = np.unique(lab, return_counts=True); zs = {}; runs = []
    for z in range(Z):
        flat = lab[z].ravel()
        brk = np.r_[True, flat[1:] != flat[:-1]]; brk[::X] = True
        s = np.flatnonzero(brk); e = np.r_[s[1:], flat.size]; k = flat[s] > 0; s, e = s[k], e[k]
        runs.append(np.c_[s // X, s % X, e - s, flat[s]].ravel().tolist())
        for i in np.unique(flat[s]).tolist(): zs.setdefault(i, [z, z])[1] = z
    cells = {int(i): [round(float(c)*XY_UM**2*Z_UM, 1), *zs[int(i)]] for i, c in zip(ids, n) if i > 0}
    (LBL/f"{name}.js").write_text(f"LBL['{name}']=" + json.dumps(dict(cells=cells, runs=runs), separators=(",", ":")), encoding="utf-8")

gray = (vol*255).astype(np.uint8)
for z in range(Z): Image.fromarray(gray[z]).save(IMG/f"orig_{z}.jpg", quality=88)
render("orig")
notes_file = ROOT/"notes.md"
notes = dict(re.findall(r"^## (\S+)\n(.*?)(?=^## |\Z)", notes_file.read_text(encoding="utf-8"), re.M | re.S)) if notes_file.exists() else {}
cards = []
for mid, info in INFO.items():
    d = OUT/mid; m = read_json(d/"meta.json")
    c = dict(id=mid, info=info, ok=False, note=notes.get(mid, "").strip(),
             status=m.get("status", "not run"), reason=m.get("reason", m.get("error", "not run")),
             settings=m.get("settings"),
             runtime={k: m.get(k) for k in ("package", "version", "weights", "device", "gpu") if m.get(k) is not None})
    if (m.get("status") == "ok" and m.get("input_hash") == meta.get("sha256")
            and (d/"labels.tif").is_file() and (d/"labels_clean.tif").is_file()):
        c["ok"] = True
        for kind, f in (("raw", "labels.tif"), ("clean", "labels_clean.tif")):
            lab = tifffile.imread(d/f)
            ids, counts = np.unique(lab[lab > 0], return_counts=True)
            if len(ids) and counts.max() > BG_FRACTION*lab.size:
                c[f"bg_{kind}"] = round(100*float(counts.max())/lab.size, 1)
                lab = np.where(lab == ids[counts.argmax()], 0, lab)
            for z in range(Z):
                rgba = np.zeros((Y, X, 4), np.uint8)
                e = find_boundaries(lab[z], mode="inner")
                rgba[e, :3] = LUT[lab[z][e] % 4096]; rgba[e, 3] = 255
                Image.fromarray(rgba).save(IMG/f"{mid}_{kind}_{z}.png")
            render(f"{mid}_{kind}", lab)
            c[kind] = stats(lab, m.get("seconds"), m.get("peak_gpu_gb"))
            write_lookup(f"{mid}_{kind}", lab)
    pred = sorted((d/"cellseg3d_intermediate").glob("*.tif")) if c["ok"] else []
    if pred:
        fg = tifffile.imread(pred[-1])[m["settings"]["foreground_channel"]] > WNET_THRESHOLD
        c["pred"] = round(100*float(fg.mean()), 1)
        for z in range(Z):
            rgba = np.zeros((Y, X, 4), np.uint8); rgba[fg[z]] = (178, 143, 217, 110)
            e = find_boundaries(fg[z], mode="inner"); rgba[e] = (178, 143, 217, 255)
            Image.fromarray(rgba).save(IMG/f"{mid}_pred_{z}.png")
    cards.append(c)
(SITE/"data.js").write_text("window.DATA=" + json.dumps(dict(meta=meta, cards=cards)), encoding="utf-8")

(SITE/"index.html").write_text((ROOT/"scripts"/"site_template.html").read_text(encoding="utf-8"), encoding="utf-8")
print("Open", SITE/"index.html")
