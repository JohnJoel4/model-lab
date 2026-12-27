"""Builds the seven notebooks from the plain-text cells below, so diffs stay readable.

Saved outputs are kept when a notebook's code is unchanged and cleared when it changes.
The workflow then runs only the notebooks without outputs."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "notebooks"
RAW = "https://colab.research.google.com/github/JohnJoel4/ResNet-50/blob/main/notebooks/"
SETUP = '''import os, sys
if "google.colab" in sys.modules and not os.path.exists("/content/model-lab"):
    !git clone -q https://github.com/JohnJoel4/ResNet-50 /content/model-lab
    !pip install -q -r /content/model-lab/requirements.txt
sys.path.insert(0, "/content/model-lab" if "google.colab" in sys.modules else "..")
import numpy as np, torch, matplotlib.pyplot as plt
from PIL import Image
import lab
from lab import A, B, MUTED, device
print(torch.__version__, "|", lab.hardware())'''

NB = {}

NB["01-classification"] = [
"""# ResNet-50 vs ViT-B/16
**Question:** a 2015 convolutional network or a 2020 transformer: which one labels photos better, and does its confidence mean anything?

Two steps: one photo to see how they behave, then 500 labelled ImageNet **validation** photos to measure it.

Original single-model runs: [ResNet-50](https://gist.github.com/JohnJoel4/6c901793461812f9182c69f9c351e6ff) · [ViT](https://gist.github.com/JohnJoel4/5f3cbe07c2a366e4a38e83eccbf2a354)""",
"$SETUP",
'''from torchvision.models import resnet50, ResNet50_Weights
from transformers import AutoImageProcessor, ViTForImageClassification
weights = ResNet50_Weights.IMAGENET1K_V2
labels = weights.meta["categories"]
resnet = resnet50(weights=weights).to(device).eval()
prep = weights.transforms()
repo = "google/vit-base-patch16-224"
proc = AutoImageProcessor.from_pretrained(repo)
vit = ViTForImageClassification.from_pretrained(repo).to(device).eval()

models = {
    "ResNet-50": lambda im: resnet(prep(im)[None].to(device))[0].softmax(0).cpu(),
    "ViT-B/16": lambda im: vit(**proc(images=im, return_tensors="pt").to(device)).logits[0].softmax(0).cpu(),
}
size = {"ResNet-50": lab.params_m(resnet), "ViT-B/16": lab.params_m(vit)}
size''',
"## One photo\nEach model gets its own native preprocessing, and that preprocessing is inside the timing.",
'''from skimage import data
photo = Image.fromarray(data.astronaut()).convert("RGB")
out, single = {}, {}
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), layout="constrained", width_ratios=[1, 1.5, 1.5])
axes[0].imshow(photo); axes[0].axis("off"); axes[0].set_title("Input")
for ax, (name, fn), color in zip(axes[1:], models.items(), [A, B]):
    scores, out[name] = lab.bench(lambda: fn(photo))
    p, i = scores.topk(5)
    single[name] = [[labels[k], round(float(v), 4)] for v, k in zip(p, i)]
    ax.barh([labels[k] for k in i.tolist()], p.tolist(), color=color)
    ax.invert_yaxis(); ax.set(xlim=(0, 1), title=f"{name}: top five")
lab.figure(fig, "01-classification-photo")
single''',
"""## 500 labelled photos
Imagenette is a 10-class slice of ImageNet. Its own validation split mixes in ImageNet *training* photos, which both models have already seen. So only files named `ILSVRC2012_val_*` are used here: the 50 real validation photos for each of the 10 classes.

Both models still choose between all 1,000 labels, so a near-duplicate label ("tape player" for "cassette player") counts as wrong.""",
'''import tarfile
from collections import Counter
archive = lab.download("https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz")
folder = lab.CACHE / "imagenette2-320"
if not folder.exists():
    with tarfile.open(archive) as t:
        t.extractall(lab.CACHE, filter="data")
wnid = {"n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491, "n03028079": 497,
        "n03394916": 566, "n03417042": 569, "n03425413": 571, "n03445777": 574, "n03888257": 701}
files = sorted(p for p in folder.rglob("ILSVRC2012_val_*") if not p.name.startswith("._"))
truth = np.array([wnid[p.parent.name] for p in files])
print(len(files), "photos;", {labels[k]: v for k, v in Counter(truth.tolist()).items()})''',
'''preds = {}
with torch.inference_mode():
    for name, fn in models.items():
        conf, idx = [], []
        for p in files:
            v, k = fn(Image.open(p).convert("RGB")).topk(5)
            conf.append(float(v[0])); idx.append(k.numpy())
        preds[name] = (np.array(conf), np.stack(idx))
summary = {}
for name, (conf, idx) in preds.items():
    ok = idx[:, 0] == truth
    summary[name] = dict(params_M=size[name], **out[name], n=len(ok), top1=round(float(ok.mean()), 4),
        top1_ci95=lab.wilson(int(ok.sum()), len(ok)), top5=round(float((idx == truth[:, None]).any(1).mean()), 4),
        mean_confidence=round(float(conf.mean()), 4), photo_top5=single[name])
a, b = [preds[n][1][:, 0] == truth for n in models]
from scipy.stats import binomtest
only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
p_value = float(binomtest(only_a, only_a + only_b).pvalue) if only_a + only_b else 1.0
paired = {"only_resnet_right": only_a, "only_vit_right": only_b, "both_wrong": int((~a & ~b).sum()), "mcnemar_exact_p": round(p_value, 4)}
per_class = []
for k in sorted(set(truth.tolist())):
    here = truth == k
    row = {"class": labels[k], "n": int(here.sum())}
    for name, (_, idx) in preds.items():
        first = idx[here, 0]; wrong = Counter(labels[j] for j in first.tolist() if j != k).most_common(1)
        row[name] = round(float((first == k).mean()), 4); row[name + " most common mistake"] = list(wrong[0]) if wrong else None
    per_class.append(row)
print(summary); print(paired); per_class''',
'''fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
names = list(summary)
for i, (n, c) in enumerate(zip(names, [A, B])):
    s = summary[n]; lo, hi = s["top1_ci95"]
    axes[0].barh(i, s["top1"], color=c, xerr=[[s["top1"] - lo], [hi - s["top1"]]], error_kw=dict(ecolor="#0f172a", capsize=4))
    axes[0].text(0.02, i, f"{s['top1']:.1%}", color="white", va="center", weight="bold")
    axes[1].barh([i + 0.18, i - 0.18], [s["mean_confidence"], s["top1"]], height=0.32, color=[c, c], alpha=1)
    axes[1].patches[-2].set_alpha(0.4)
    axes[1].text(s["mean_confidence"] + 0.01, i + 0.18, f"average confidence {s['mean_confidence']:.1%}", va="center", fontsize=9, color=MUTED)
    axes[1].text(s["top1"] + 0.01, i - 0.18, f"actually right {s['top1']:.1%}", va="center", fontsize=9, color=MUTED)
for ax, t in zip(axes, ["Top-1 accuracy, 500 photos (95% interval)", "Stated confidence vs real accuracy"]):
    ax.set_yticks(range(2), names); ax.invert_yaxis(); ax.set(title=t)
axes[0].set_xlim(0, 1); axes[1].set_xlim(0, 1.45); axes[1].set_xticks([0, .5, 1])
lab.figure(fig, "01-classification-accuracy")
lab.save("01", "classification", models=summary, paired=paired, per_class=per_class)''',
"## Where they go wrong\nThe mistakes are not spread evenly.",
'''rows = sorted(per_class, key=lambda r: r["ResNet-50"] + r["ViT-B/16"])
fig, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
for i, r in enumerate(rows):
    a, b = r["ResNet-50"], r["ViT-B/16"]
    ax.plot([a, b], [i, i], color="#cbd5e1", lw=2, zorder=1)
    ax.scatter(a, i - .09, color=A, s=70, zorder=2, label="ResNet-50" if i == 0 else None)
    ax.scatter(b, i + .09, color=B, s=70, zorder=2, label="ViT-B/16" if i == 0 else None)
ax.set_yticks(range(len(rows)), [r["class"] for r in rows]); ax.invert_yaxis()
ax.set(xlim=(0, 1.03), xlabel="Share of 50 photos labelled correctly", title="Accuracy by class"); ax.grid(axis="x", color="#e2e8f0"); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower left")
lab.figure(fig, "01-classification-classes")''',
"## Limits\nTen classes, 500 photos. The intervals show how much sampling luck remains. Confidence comparisons depend on how each checkpoint was trained (the ResNet weights used label smoothing and mixing, which push scores down), so a lower score is not a worse model.",
]

NB["02-detection"] = [
"""# YOLOv8 Nano vs Faster R-CNN
**Question:** how much accuracy do you give up for a detector small enough to run anywhere?

One photo first, then 100 COCO validation photos scored with the official COCO metric.

Original run: [YOLOv8 Nano](https://gist.github.com/JohnJoel4/475d2b6e5aa78ee1c3ceb92f50bab81b)""",
"$SETUP",
'''from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from ultralytics import YOLO
from PIL import ImageDraw
w = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
rcnn = fasterrcnn_resnet50_fpn(weights=w, box_score_thresh=0.001).to(device).eval()
to_tensor = w.transforms()
yolo = YOLO(str(lab.CACHE / "yolov8n.pt"))
names80 = yolo.names

def run_yolo(im, conf=0.001):
    r = yolo.predict(im, device=device, imgsz=640, conf=conf, iou=0.7, max_det=300, verbose=False)[0].boxes
    return [(names80[int(c)], float(s), b) for c, s, b in zip(r.cls.tolist(), r.conf.tolist(), r.xyxy.tolist())]

@torch.inference_mode()
def run_rcnn(im, conf=0.001):
    r = rcnn([to_tensor(im).to(device)])[0]
    return [(w.meta["categories"][c], s, b) for c, s, b in zip(r["labels"].tolist(), r["scores"].tolist(), r["boxes"].tolist()) if s >= conf]

models = {"YOLOv8n": run_yolo, "Faster R-CNN": run_rcnn}
size = {"YOLOv8n": lab.params_m(yolo.model), "Faster R-CNN": lab.params_m(rcnn)}
size''',
"## 100 COCO photos\nThe first 100 validation photos by ID, so the sample is fixed and not hand-picked. The metric is mean average precision (mAP): one number for finding the right objects *and* placing the boxes well, averaged over 80 classes.",
'''import json, contextlib, io
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
with contextlib.redirect_stdout(io.StringIO()):
    gt = COCO(str(lab.coco("instances")))
ids = sorted(gt.getImgIds())[:100]
cat_id = {c["name"]: c["id"] for c in gt.loadCats(gt.getCatIds())}
info = {i["id"]: i for i in gt.loadImgs(ids)}
images = {i: lab.coco_image(info[i]["file_name"]) for i in ids}

summary, detections = {}, {}
for name, fn in models.items():
    dets = {i: fn(images[i]) for i in ids}
    detections[name] = dets
    rows = [dict(image_id=i, category_id=cat_id[c], score=s, bbox=[b[0], b[1], b[2] - b[0], b[3] - b[1]])
            for i in ids for c, s, b in dets[i]]
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(gt, gt.loadRes(rows), "bbox"); ev.params.imgIds = ids
        ev.evaluate(); ev.accumulate(); ev.summarize()
    # Scoring needs every weak box; everyday use does not. Time each at its library's default cut-off.
    if name == "Faster R-CNN": rcnn.roi_heads.score_thresh = 0.05
    speed = [lab.bench(lambda: fn(images[i], 0.25 if name == "YOLOv8n" else 0.05), repeats=3)[1]["median_ms"] for i in ids[:10]]
    rcnn.roi_heads.score_thresh = 0.001
    t = dict(median_ms=round(float(np.median(speed)), 1), per_photo_ms=speed, threads=torch.get_num_threads())
    summary[name] = dict(params_M=size[name], **t, n=len(ids), mAP=round(ev.stats[0], 4), mAP50=round(ev.stats[1], 4),
                         mAP_small=round(ev.stats[3], 4), mAP_medium=round(ev.stats[4], 4), mAP_large=round(ev.stats[5], 4))
summary''',
"## Same photo, both detectors\nThe photo is the one in the sample with the most labelled objects, so there is something to miss. Boxes below a score of 0.40 are hidden.",
'''pick = max(ids, key=lambda i: len(gt.getAnnIds(imgIds=i, iscrowd=False)))
n_true = len(gt.getAnnIds(imgIds=pick, iscrowd=False))
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), layout="constrained")
shown = {}
for ax, (name, dets), color in zip(axes, detections.items(), [A, B]):
    pic = images[pick].copy(); d = ImageDraw.Draw(pic)
    keep = [x for x in dets[pick] if x[1] >= 0.40]
    for c, s, b in keep:
        d.rectangle(b, outline=color, width=3)
        d.text((b[0] + 4, b[1] + 3), f"{c} {s:.2f}", fill="white", stroke_width=2, stroke_fill="black")
    shown[name] = len(keep)
    ax.imshow(pic); ax.axis("off"); ax.set_title(f"{name}: {len(keep)} boxes ({n_true} objects labelled)")
lab.figure(fig, "02-detection-photo")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained", width_ratios=[2, 1])
groups = ["mAP", "mAP_small", "mAP_medium", "mAP_large"]; x = np.arange(4)
for k, (n, c) in enumerate(zip(summary, [A, B])):
    bars = axes[0].bar(x + (k - .5) * .38, [summary[n][g] for g in groups], .36, color=c, label=n)
    axes[0].bar_label(bars, fmt="%.2f", fontsize=9)
    axes[1].barh(k, summary[n]["median_ms"], color=c)
    axes[1].text(summary[n]["median_ms"], k, f"  {summary[n]['median_ms']:,.0f} ms", va="center")
axes[0].set_xticks(x, ["All", "Small objects", "Medium", "Large"]); axes[0].legend(frameon=False)
axes[0].set_title("COCO mAP, 100 photos (higher is better)")
axes[1].set_yticks([0, 1], list(summary)); axes[1].invert_yaxis(); axes[1].set_title("Time per photo (median of 10)"); axes[1].margins(x=.3)
lab.figure(fig, "02-detection-accuracy")
lab.save("02", "detection", models=summary, example={"image_id": pick, "labelled_objects": n_true, "boxes_at_0.40": shown})''',
"## Limits\nmAP on 100 photos is noisy, especially by object size, and is not comparable to published figures on all 5,000. YOLO resizes to 640 px while Faster R-CNN uses about 800 px, which costs it time and helps it with small objects.",
]

NB["03-segmentation"] = [
"""# SAM vs Mask R-CNN
**Question:** both draw outlines. Does the famous general model beat the older specialist at cutting out a person?

SAM is told *where* with one point. Mask R-CNN is told nothing and only knows 80 classes.

Original run: [SAM](https://gist.github.com/JohnJoel4/b5843828142bcfa2278546ffe8212010)""",
"$SETUP",
'''from transformers import SamModel, SamProcessor
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
repo = "facebook/sam-vit-base"
proc = SamProcessor.from_pretrained(repo)
sam = SamModel.from_pretrained(repo).to(device).eval()
w = MaskRCNN_ResNet50_FPN_Weights.COCO_V1
rcnn = maskrcnn_resnet50_fpn(weights=w).to(device).eval()
to_tensor = w.transforms()

@torch.inference_mode()
def run_sam(im, xy):
    """All three candidate masks plus SAM's own quality score for each."""
    batch = proc(images=im, input_points=[[list(xy)]], return_tensors="pt")
    original, resized = batch.pop("original_sizes"), batch.pop("reshaped_input_sizes")
    out = sam(**batch.to(device))
    m = proc.image_processor.post_process_masks(out.pred_masks.cpu(), original, resized)[0][0].numpy()
    return m, out.iou_scores[0, 0].cpu().numpy()

@torch.inference_mode()
def run_rcnn(im, xy):
    """Highest-scoring person whose mask covers the point, or None if it found nobody there."""
    r = rcnn([to_tensor(im).to(device)])[0]
    for m, l, s in zip(r["masks"], r["labels"], r["scores"]):
        mask = (m[0] > 0.5).cpu().numpy()
        if l == 1 and s >= 0.5 and mask[xy[1], xy[0]]:
            return mask
    return None

def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))
size = {"SAM ViT-B": lab.params_m(sam), "Mask R-CNN": lab.params_m(rcnn)}
size''',
"## One photo: what does one point mean?\nA point on a face could mean the face, the head or the whole person. SAM answers with three masks and rates each one.",
'''from skimage import data
photo = Image.fromarray(data.astronaut()).convert("RGB")
point = (220, 130)
masks, quality = run_sam(photo, point)
person = run_rcnn(photo, point)
def overlay(im, mask, color):
    rgb = np.array(im).astype(float); c = np.array([int(color[i:i+2], 16) for i in (1, 3, 5)])
    rgb[mask] = rgb[mask] * .45 + c * .55
    return rgb.astype(np.uint8)
order = np.argsort([m.sum() for m in masks]); best = int(quality.argmax())
fig, axes = plt.subplots(1, 4, figsize=(15, 4.4), layout="constrained")
for ax, k in zip(axes, order):
    ax.imshow(overlay(photo, masks[k], A)); ax.scatter(*point, c="white", edgecolor="black", s=60)
    ax.set_title(f"SAM, self-rated {quality[k]:.2f}" + (" (chosen)" if k == best else ""))
axes[3].imshow(overlay(photo, person, B) if person is not None else photo); axes[3].set_title("Mask R-CNN: person")
for ax in axes: ax.axis("off")
lab.figure(fig, "03-segmentation-photo")
example = {"point": point, "sam_quality": quality.round(3).tolist(), "sam_mask_share": [round(float(m.mean()), 4) for m in masks],
           "chosen": best, "agreement_iou": round(iou(masks[best], person), 4) if person is not None else None}
example''',
"""## 40 people with hand-drawn outlines
The first 40 COCO validation photos whose largest person covers at least 5% of the picture. The prompt is the most interior point of the human-drawn outline. IoU is the overlap with that outline: 1.0 is perfect.

SAM gets three readings: the mask it rates highest, the largest of its three (a rule you could use in practice), and the best of the three (which needs the answer, so it is only a ceiling).""",
'''import contextlib, io
from scipy.ndimage import distance_transform_edt
from pycocotools.coco import COCO
with contextlib.redirect_stdout(io.StringIO()):
    gt = COCO(str(lab.coco("instances")))
cases = []
for i in sorted(gt.getImgIds(catIds=[1])):
    anns = gt.loadAnns(gt.getAnnIds(imgIds=i, catIds=[1], iscrowd=False)); meta = gt.loadImgs(i)[0]
    if not anns: continue
    ann = max(anns, key=lambda a: a["area"])
    if ann["area"] >= .05 * meta["width"] * meta["height"]: cases.append((meta, ann))
    if len(cases) == 40: break
rows = []
for meta, ann in cases:
    im, true = lab.coco_image(meta["file_name"]), gt.annToMask(ann).astype(bool)
    y, x = np.unravel_index(distance_transform_edt(np.pad(true, 1)).argmax(), (true.shape[0] + 2, true.shape[1] + 2))
    xy = (int(x) - 1, int(y) - 1)
    m, q = run_sam(im, xy); r = run_rcnn(im, xy)
    each = [iou(k, true) for k in m]
    rows.append(dict(image_id=meta["id"], sam=each[int(q.argmax())], sam_best=max(each), sam_largest=each[int(np.argmax([k.sum() for k in m]))], rcnn=iou(r, true) if r is not None else 0.0, missed=r is None))
get = lambda k: np.array([r[k] for r in rows])
_, t_sam = lab.bench(lambda: run_sam(photo, point)); _, t_rcnn = lab.bench(lambda: run_rcnn(photo, point))
def stats(k):
    v = get(k); return dict(n=len(v), mean_iou=round(float(v.mean()), 4), mean_iou_ci95=lab.bootstrap(lambda ix: v[ix].mean(), len(v)), median_iou=round(float(np.median(v)), 4))
summary = {"SAM ViT-B": dict(params_M=size["SAM ViT-B"], **t_sam, **stats("sam")),
           "Mask R-CNN": dict(params_M=size["Mask R-CNN"], **t_rcnn, **stats("rcnn"), missed=int(get("missed").sum()))}
oracle, largest = stats("sam_best"), stats("sam_largest")
print(summary, oracle, largest)''',
'''fig, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
rng = np.random.default_rng(0)
for i, (label, k, c) in enumerate([("SAM, its own pick", "sam", A), ("SAM, largest of its three", "sam_largest", "#4d8fd1"), ("SAM, best of its three", "sam_best", "#7fb2e5"), ("Mask R-CNN", "rcnn", B)]):
    v = get(k); ax.scatter(v, i + rng.uniform(-.17, .17, len(v)), color=c, alpha=.65, s=30, linewidth=0)
    ax.plot([v.mean()] * 2, [i - .32, i + .32], color="#0f172a", lw=2.5)
    ax.text(1.03, i, f"mean {v.mean():.2f}", va="center", weight="bold")
ax.set_yticks(range(4), ["SAM, its own pick", "SAM, largest of its three", "SAM, best of its three", "Mask R-CNN"]); ax.invert_yaxis()
ax.set(xlim=(-.02, 1.15), xlabel="Overlap with the human outline (IoU)", title="Each dot is one person, 40 photos"); ax.set_xticks(np.arange(0, 1.1, .2))
lab.figure(fig, "03-segmentation-accuracy")
lab.save("03", "segmentation", models=summary, sam_best_of_three=oracle, sam_largest_of_three=largest, example=example, per_image=rows)''',
"## Limits\nMask R-CNN was trained on COCO people and is tested on COCO people, so this is its home ground; SAM can outline things Mask R-CNN has no class for. Taking the largest mask suits whole people; it would be the wrong rule for picking out a small part. The prompt point comes from the true outline, which is a help only SAM receives. COCO's outlines are rough polygons.",
]

NB["04-depth"] = [
"""# MiDaS (DPT-Hybrid) vs Depth Anything V2 Small
**Question:** how close does each get to *measured* depth from a single photo?

Agreement between two models proves nothing about either. So this uses a Middlebury scene that comes with measured disparity.

Original run: [MiDaS](https://gist.github.com/JohnJoel4/d76926b5520560a262111784a9bcb0a2)""",
"$SETUP",
'''from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from scipy.stats import spearmanr
repos = {"MiDaS DPT-Hybrid": "Intel/dpt-hybrid-midas", "Depth Anything V2 S": "depth-anything/Depth-Anything-V2-Small-hf"}
loaded = {n: (AutoImageProcessor.from_pretrained(r), AutoModelForDepthEstimation.from_pretrained(r).to(device).eval()) for n, r in repos.items()}
@torch.inference_mode()
def depth(name, im):
    proc, model = loaded[name]
    raw = model(**proc(images=im, return_tensors="pt").to(device)).predicted_depth
    return torch.nn.functional.interpolate(raw[:, None], size=im.size[::-1], mode="bicubic", align_corners=False)[0, 0].cpu().numpy()
size = {n: lab.params_m(m) for n, (_, m) in loaded.items()}
size''',
"## Against measured depth\nBoth models output *relative inverse depth*: bigger means closer, with no units. Disparity from a stereo rig is the same kind of quantity, so after fitting one scale and one offset per model the maps can be compared directly.",
'''from skimage import data
left, _, disparity = data.stereo_motorcycle()
scene = Image.fromarray(left).convert("RGB")
valid = np.isfinite(disparity) & (disparity > 0)
pred, summary, fitted = {}, {}, {}
for name in repos:
    pred[name], t = lab.bench(lambda: depth(name, scene))
    x, y = pred[name][valid], disparity[valid]
    s, o = np.polyfit(x, y, 1)
    fitted[name] = pred[name] * s + o
    err = np.abs(fitted[name] - disparity)
    summary[name] = dict(params_M=size[name], **t, rank_correlation=round(float(spearmanr(x, y).statistic), 4),
        median_error_px=round(float(np.median(err[valid])), 3), mean_error_px=round(float(err[valid].mean()), 3),
        disparity_range_px=[round(float(q), 1) for q in np.percentile(y, [1, 99])])
summary''',
'''lo, hi = np.percentile(disparity[valid], [1, 99])
fig, axes = plt.subplots(2, 3, figsize=(14, 6.8), layout="constrained")
axes[0, 0].imshow(scene); axes[0, 0].set_title("Input photo")
axes[1, 0].imshow(np.where(valid, disparity, np.nan), cmap="magma", vmin=lo, vmax=hi); axes[1, 0].set_title("Measured (bright = near)")
for k, n in enumerate(repos, 1):
    axes[0, k].imshow(fitted[n], cmap="magma", vmin=lo, vmax=hi); axes[0, k].set_title(n)
    e = axes[1, k].imshow(np.where(valid, np.abs(fitted[n] - disparity), np.nan), cmap="Blues", vmin=0, vmax=10)
    axes[1, k].set_title(f"Error, median {summary[n]['median_error_px']:.1f} px")
for ax in axes.flat: ax.axis("off")
fig.colorbar(e, ax=axes[1, 1:], shrink=.8, label="px of disparity")
lab.figure(fig, "04-depth-measured")''',
"## Three everyday photos\nNo measurements here, so the number is only how much the two models agree on what is nearer.",
'''photos = {"astronaut": data.astronaut(), "coffee": data.coffee(), "cat": data.chelsea()}
fig, axes = plt.subplots(3, 3, figsize=(11, 9), layout="constrained")
agreement = {}
for row, (label, arr) in zip(axes, photos.items()):
    im = Image.fromarray(arr).convert("RGB"); maps = [depth(n, im) for n in repos]
    agreement[label] = round(float(spearmanr(maps[0].ravel(), maps[1].ravel()).statistic), 4)
    row[0].imshow(im)
    for ax, m, n in zip(row[1:], maps, repos): ax.imshow(m, cmap="magma"); ax.set_title(n)
    row[0].set_title(f"{label}: agreement {agreement[label]:.2f}")
    for ax in row: ax.axis("off")
lab.figure(fig, "04-depth-photos")
lab.save("04", "depth", models=summary, agreement=agreement)''',
"## Limits\nOne measured scene, indoors, at close range: a check, not a ranking. The scale and offset are fitted using the true answer, which no real application has. Neither checkpoint gives metres.",
]

NB["05-vision-language"] = [
"""# CLIP vs BLIP
**Question:** one model matches pictures to text, the other writes text. What is each good for, and can one check the other?

They do different jobs, so there is no winner here.

Original runs: [CLIP](https://gist.github.com/JohnJoel4/b2f1e6d6c46af643c17b690059a31407) · [BLIP](https://gist.github.com/JohnJoel4/86efdfca61429d5b54ea9294aa24b632)""",
"$SETUP",
'''from transformers import CLIPModel, CLIPProcessor, BlipProcessor, BlipForConditionalGeneration
clip_repo, blip_repo = "openai/clip-vit-base-patch32", "Salesforce/blip-image-captioning-base"
clip_proc, clip = CLIPProcessor.from_pretrained(clip_repo), CLIPModel.from_pretrained(clip_repo).to(device).eval()
blip_proc, blip = BlipProcessor.from_pretrained(blip_repo), BlipForConditionalGeneration.from_pretrained(blip_repo).to(device).eval()
@torch.inference_mode()
def rank(im, options):
    return clip(**clip_proc(text=options, images=im, return_tensors="pt", padding=True).to(device)).logits_per_image[0].softmax(0).tolist()
@torch.inference_mode()
def caption(im):
    ids = blip.generate(**blip_proc(images=im, return_tensors="pt").to(device), max_new_tokens=32, do_sample=False)
    return blip_proc.decode(ids[0], skip_special_tokens=True)
size = {"CLIP ViT-B/32": lab.params_m(clip), "BLIP base": lab.params_m(blip)}
size''',
"## CLIP must choose from your list\nThe same photo, with and without the right answer in the list. When nothing fits, CLIP still spreads 100% across what it was given.",
'''from skimage import data
photo = Image.fromarray(data.astronaut()).convert("RGB")
good = ["an astronaut in a spacesuit", "a firefighter in uniform", "a pilot inside a cockpit", "an empty room"]
bad = ["a firefighter in uniform", "a plate of food", "a sports car", "an empty room"]
scores_good, t_clip = lab.bench(lambda: rank(photo, good)); scores_bad = rank(photo, bad)
text, t_blip = lab.bench(lambda: caption(photo))
fig, axes = plt.subplots(1, 3, figsize=(15, 3.9), layout="constrained", width_ratios=[1, 1.4, 1.4])
axes[0].imshow(photo); axes[0].axis("off"); axes[0].set_title("BLIP wrote:"); axes[0].text(0, 1.0, "", transform=axes[0].transAxes)
axes[0].text(.5, -.06, f"“{text}”", transform=axes[0].transAxes, ha="center", va="top", wrap=True, fontsize=10)
for ax, opts, s, t in [(axes[1], good, scores_good, "CLIP: right answer in the list"), (axes[2], bad, scores_bad, "CLIP: right answer removed")]:
    bars = ax.barh(opts, s, color=A); ax.bar_label(bars, fmt="{:.0%}", padding=3); ax.invert_yaxis(); ax.set(xlim=(0, 1.12), title=t); ax.set_xticks([0, .5, 1])
lab.figure(fig, "05-vision-language-photo")
print(text)''',
"""## 100 COCO photos
**CLIP:** given a photo and 100 human captions, one for each photo, does it pick the right one?

**BLIP, checked by CLIP:** for each photo, compare CLIP's similarity for BLIP's caption with its similarity for a human's.""",
'''import json
caps = json.loads(lab.coco("captions").read_text())
first = {}
for a in sorted(caps["annotations"], key=lambda a: a["id"]): first.setdefault(a["image_id"], a["caption"].strip())
name = {i["id"]: i["file_name"] for i in caps["images"]}
ids = sorted(name)[:100]
images = [lab.coco_image(name[i]) for i in ids]; human = [first[i] for i in ids]
written = [caption(im) for im in images]
@torch.inference_mode()
def embed(texts):
    out = clip_proc(text=texts, return_tensors="pt", padding=True, truncation=True).to(device)
    return torch.nn.functional.normalize(clip.get_text_features(**out), dim=-1).cpu()
with torch.inference_mode():
    pics = torch.nn.functional.normalize(torch.cat([clip.get_image_features(**clip_proc(images=im, return_tensors="pt").to(device)) for im in images]), dim=-1).cpu()
sim = pics @ embed(human).T
place = (sim > sim.diag()[:, None]).sum(1).numpy()
to_human = sim.diag().numpy(); to_blip = (pics * embed(written)).sum(1).numpy()
n = len(ids); hit = int((place == 0).sum())
summary = {"CLIP ViT-B/32": dict(params_M=size["CLIP ViT-B/32"], **t_clip, n=n, caption_top1=round(hit / n, 4), caption_top1_ci95=lab.wilson(hit, n), caption_top5=round(float((place < 5).mean()), 4)),
           "BLIP base": dict(params_M=size["BLIP base"], **t_blip, n=n, clip_similarity=round(float(to_blip.mean()), 4), human_caption_similarity=round(float(to_human.mean()), 4), preferred_over_human=round(float((to_blip > to_human).mean()), 4))}
summary''',
'''low = np.argsort(to_blip - to_human)[:2]; high = np.argsort(to_human - to_blip)[:1]; picks = [*low, *high]
fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), layout="constrained", width_ratios=[1.35, 1, 1, 1])
ax = axes[0]; lim = [min(to_human.min(), to_blip.min()) - .01, max(to_human.max(), to_blip.max()) + .01]
ax.plot(lim, lim, color="#94a3b8", lw=1); ax.scatter(to_human, to_blip, color=A, alpha=.65, s=28, linewidth=0); ax.scatter(to_human[picks], to_blip[picks], color=B, s=45)
ax.set(xlim=lim, ylim=lim, xlabel="CLIP similarity, human caption", ylabel="CLIP similarity, BLIP caption", title="100 photos (above line: BLIP preferred)")
import textwrap
for ax, k, tag in zip(axes[1:], picks, ["Weakest vs human", "Second weakest", "Strongest vs human"]):
    ax.imshow(images[k]); ax.axis("off"); ax.set_title(tag)
    ax.text(0, -.04, "\\n".join(textwrap.wrap("BLIP: " + written[k], 38) + textwrap.wrap("Human: " + human[k], 38)), transform=ax.transAxes, va="top", fontsize=9)
lab.figure(fig, "05-vision-language-coco")
lab.save("05", "vision-language", models=summary, photo=dict(blip_caption=text, clip_with_answer=dict(zip(good, scores_good)), clip_without_answer=dict(zip(bad, scores_bad))),
         examples=[dict(image_id=ids[k], blip=written[k], human=human[k]) for k in picks])''',
"## Limits\nCLIP similarity is one model's opinion, not a judgement of truth: it can like a caption that is wrong. Choosing among 100 captions is much easier than choosing among thousands. BLIP's training mix included COCO captions, so these photos are familiar ground in style.",
]

NB["06-speech"] = [
"""# Whisper Tiny vs Wav2Vec2 Base
**Question:** which small speech model makes fewer mistakes, and what kind?

The original run used one clip. This uses all the clips in a small LibriSpeech validation sample.

Original run: [Whisper](https://gist.github.com/JohnJoel4/8b1ebe30fe6c8e70a0bde95086b33ab0)""",
"$SETUP",
'''import io, soundfile as sf, pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files
from transformers import WhisperProcessor, WhisperForConditionalGeneration, Wav2Vec2Processor, Wav2Vec2ForCTC
source = "hf-internal-testing/librispeech_asr_dummy"
path = next(p for p in sorted(list_repo_files(source, repo_type="dataset")) if "validation" in p and p.endswith(".parquet"))
clips = []
for r in pq.read_table(hf_hub_download(source, path, repo_type="dataset"), columns=["audio", "text"]).to_pylist():
    audio, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
    assert sr == 16000 and audio.ndim == 1
    clips.append((audio, r["text"]))
seconds = [len(a) / 16000 for a, _ in clips]
print(len(clips), "clips,", round(sum(seconds) / 60, 1), "minutes; longest", round(max(seconds), 1), "s")''',
'''w_proc = WhisperProcessor.from_pretrained("openai/whisper-tiny"); whisper = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny").to(device).eval()
v_proc = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h"); wav2vec = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").to(device).eval()
@torch.inference_mode()
def run_whisper(audio):
    parts = [audio[i:i + 30 * 16000] for i in range(0, len(audio), 30 * 16000)]  # Whisper reads 30 s at a time
    out = [w_proc.batch_decode(whisper.generate(w_proc(p, sampling_rate=16000, return_tensors="pt").input_features.to(device), language="en", task="transcribe", max_new_tokens=220), skip_special_tokens=True)[0] for p in parts]
    return " ".join(out).strip()
@torch.inference_mode()
def run_wav2vec(audio):
    return v_proc.batch_decode(wav2vec(v_proc(audio, sampling_rate=16000, return_tensors="pt").input_values.to(device)).logits.argmax(-1))[0]
models = {"Whisper Tiny": run_whisper, "Wav2Vec2 Base": run_wav2vec}
size = {"Whisper Tiny": lab.params_m(whisper), "Wav2Vec2 Base": lab.params_m(wav2vec)}
for n, fn in models.items(): print(n, "→", fn(clips[0][0]))
print("Reference →", clips[0][1])''',
"## Word error rate over every clip\nThe same text clean-up is applied to both models and the reference (lower case, no punctuation, \"Mr.\" becomes \"mister\"), so nobody is marked down for style. Word error rate counts wrong, missing and extra words against the number of words spoken.",
'''import jiwer
clean = w_proc.tokenizer.normalize
ref = [clean(t) for _, t in clips]
summary, heard, per_clip = {}, {}, {}
for name, fn in models.items():
    raw = [fn(a) for a, _ in clips]; heard[name] = raw
    parts = [jiwer.process_words(r, clean(h)) for r, h in zip(ref, raw)]
    s, d, i, words = [np.array(v) for v in zip(*[(p.substitutions, p.deletions, p.insertions, p.substitutions + p.deletions + p.hits) for p in parts])]
    err = s + d + i; per_clip[name] = err / words
    _, t = lab.bench(lambda: fn(clips[0][0]))
    summary[name] = dict(params_M=size[name], **t, n=len(clips), words=int(words.sum()), WER=round(float(err.sum() / words.sum()), 4),
        WER_ci95=lab.bootstrap(lambda ix: err[ix].sum() / words[ix].sum(), len(clips)), wrong=int(s.sum()), missing=int(d.sum()), extra=int(i.sum()),
        perfect_clips=int((err == 0).sum()), real_time_factor=round(t["median_ms"] / 1000 / seconds[0], 4))
summary''',
'''fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), layout="constrained")
for i, (n, c) in enumerate(zip(summary, [A, B])):
    s = summary[n]; lo, hi = s["WER_ci95"]
    axes[0].barh(i, s["WER"], color=c, xerr=[[s["WER"] - lo], [hi - s["WER"]]], error_kw=dict(ecolor="#0f172a", capsize=4))
    axes[0].text(hi, i, f"  {s['WER']:.1%}", va="center", weight="bold")
    left = 0
    for kind, alpha in [("wrong", 1), ("missing", .6), ("extra", .3)]:
        axes[1].barh(i, s[kind], left=left, color=c, alpha=alpha, edgecolor="white", linewidth=2)
        if s[kind] > 9: axes[1].text(left + s[kind] / 2, i, s[kind], ha="center", va="center", fontsize=9.5, color="white" if alpha == 1 else "#0f172a")
        left += s[kind]
for ax, t in zip(axes, ["Word error rate, lower is better (95% interval)", "Mistakes in words: wrong, missing, extra (dark to light)"]):
    ax.set_yticks([0, 1], list(summary)); ax.invert_yaxis(); ax.set_title(t)
axes[0].margins(x=.2)
lab.figure(fig, "06-speech-accuracy")
gap = per_clip["Whisper Tiny"] - per_clip["Wav2Vec2 Base"]
examples = [dict(clip=int(k), reference=clips[k][1], **{n: heard[n][k] for n in heard}) for k in (gap.argmax(), gap.argmin())]
for e in examples: print("\\n".join(f"{k}: {v}" for k, v in e.items()), "\\n")
lab.save("06", "speech", models=summary, clips=len(clips), minutes=round(sum(seconds) / 60, 2), examples=examples)''',
"## Limits\nClean, read-aloud English from a handful of speakers. Wav2Vec2 was trained on LibriSpeech, so audiobooks are its home ground. Accents, noise and natural conversation were not tested, and Whisper also gives punctuation and handles other languages, which this score ignores.",
]

NB["07-generation"] = [
"""# Stable Diffusion 1.5 vs SDXL Base
**Question:** same prompt, seed, scheduler, steps and guidance: what does the bigger model change?

A GPU is best (T4 or better). Without one it still runs, slowly: allow an hour or more and 16 GB of memory. The original Colab run used Tiny-SD, a distilled model; this uses the full SD 1.5.

Original run: [Stable Diffusion](https://gist.github.com/JohnJoel4/35c90cd9ffe0f9b2ecb6ad0246a05242)""",
"$SETUP",
'''from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline, EulerDiscreteScheduler
import time
prompt = "A miniature green lighthouse on a rocky island, two sailboats, morning mist, watercolor on textured paper"
seed, steps, guidance = 42, 20, 7.0
def render(repo, cls, px):
    dtype = torch.float16 if device == "cuda" else torch.bfloat16
    pipe = cls.from_pretrained(repo, torch_dtype=dtype, variant="fp16", use_safetensors=True)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    if device == "cuda": pipe.enable_model_cpu_offload()
    pipe.vae.enable_slicing(); pipe.vae.enable_tiling()
    if device == "cpu": pipe.vae.to(torch.float32)
    pipe.set_progress_bar_config(disable=True)
    million = round(sum(lab.params_m(m) for m in pipe.components.values() if isinstance(m, torch.nn.Module)), 1)
    start = time.perf_counter()
    with torch.inference_mode():
        latents = pipe(prompt=prompt, height=px, width=px, num_inference_steps=steps, guidance_scale=guidance,
                       generator=torch.Generator("cpu").manual_seed(seed), output_type="latent").images
        z = latents.to(pipe.vae.device, torch.float32 if device == "cpu" else pipe.vae.dtype) / pipe.vae.config.scaling_factor
        if device == "cuda" and px == 1024: pipe.vae.to(dtype=torch.float32); z = z.to("cuda", torch.float32); pipe.vae.to("cuda")
        image = pipe.image_processor.postprocess(pipe.vae.decode(z).sample.float())[0]
    return image, dict(params_M=million, pixels=px, seconds=round(time.perf_counter() - start, 1), dtype=str(dtype))
images, summary = {}, {}
images["SD 1.5"], summary["SD 1.5"] = render("stable-diffusion-v1-5/stable-diffusion-v1-5", StableDiffusionPipeline, 512)
images["SD 1.5"].save(lab.FIGURES / "07-sd15.png"); lab.clear(); summary''',
'''images["SDXL Base"], summary["SDXL Base"] = render("stabilityai/stable-diffusion-xl-base-1.0", StableDiffusionXLPipeline, 1024)
images["SDXL Base"].save(lab.FIGURES / "07-sdxl.png"); lab.clear(); summary''',
'''fig, axes = plt.subplots(1, 2, figsize=(13, 6.9), layout="constrained")
for ax, n in zip(axes, images):
    ax.imshow(images[n]); ax.axis("off"); ax.set_title(f"{n}: {summary[n]['pixels']} px, {summary[n]['seconds']:,.0f} s")
fig.suptitle("“" + prompt + "”", fontsize=11, color=MUTED)
lab.figure(fig, "07-generation")
lab.save("07", "generation", models=summary, prompt=prompt, seed=seed, steps=steps, guidance=guidance)''',
"## Limits\nOne prompt and one seed show a difference in character, not a measured quality score. The same seed does not mean the same starting noise at two different sizes. SDXL draws four times as many pixels, so its time includes that.",
]

def lines(s):
    return s.splitlines(keepends=True)

for name, cells in NB.items():
    out = []
    for i, src in enumerate(cells):
        src = SETUP if src == "$SETUP" else src
        code = cells[i] == "$SETUP" or not src.startswith(("#", "**"))
        if i == 0:
            src += f"\n\n[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({RAW}{name}.ipynb)"
        cell = {"cell_type": "code" if code else "markdown", "id": f"c{i}", "metadata": {}, "source": lines(src)}
        if code:
            cell |= {"execution_count": None, "outputs": []}
        out.append(cell)
    nb = {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    path = OUT / f"{name}.ipynb"
    if path.exists():
        old = [c for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code"]
        new = [c for c in out if c["cell_type"] == "code"]
        if ["".join(c["source"]) for c in old] == ["".join(c["source"]) for c in new]:
            for a, b in zip(old, new):
                b["outputs"], b["execution_count"] = a["outputs"], a["execution_count"]
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
