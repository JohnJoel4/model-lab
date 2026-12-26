"""Shared helpers for the Model Lab notebooks: timing, chart style, data and saving results."""
import gc, json, math, os, platform, statistics, time, urllib.request, zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("MODEL_LAB_CACHE", ROOT / ".cache"))
FIGURES, RESULTS = ROOT / "figures", ROOT / "results"
for folder in (CACHE, FIGURES, RESULTS):
    folder.mkdir(parents=True, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
A, B, INK, MUTED, GRID = "#0a66c2", "#d9730d", "#0f172a", "#64748b", "#e2e8f0"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 160,
    "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
})


def cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown CPU"


def hardware():
    if device == "cuda":
        return torch.cuda.get_device_name()
    return f"{cpu_name()}, {torch.get_num_threads()} threads"


def _sync():
    if device == "cuda":
        torch.cuda.synchronize()


def clear():
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


@torch.inference_mode()
def bench(fn, repeats=5):
    """One untimed warm-up, then `repeats` timed runs. Returns (last result, timing dict)."""
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    fn()
    runs = []
    for _ in range(repeats):
        _sync()
        start = time.perf_counter()
        result = fn()
        _sync()
        runs.append(round(1000 * (time.perf_counter() - start), 1))
    peak = round(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else None
    return result, {"median_ms": round(statistics.median(runs), 1), "runs_ms": runs, "peak_gpu_MiB": peak}


def params_m(model):
    return round(sum(p.numel() for p in model.parameters()) / 1e6, 1)


def wilson(hits, n, z=1.96):
    """95% interval for a proportion. Behaves well for small n and rates near 0 or 1."""
    if n == 0:
        return (0.0, 1.0)
    p, d = hits / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, mid - half), 4), round(min(1.0, mid + half), 4))


def bootstrap(stat, n, rounds=2000, seed=0):
    """95% interval for stat(indices), resampling the n test items with replacement."""
    rng = np.random.default_rng(seed)
    draws = [stat(rng.integers(0, n, n)) for _ in range(rounds)]
    return tuple(round(float(q), 4) for q in np.percentile(draws, [2.5, 97.5]))


def download(url, name=None):
    path = CACHE / (name or url.rsplit("/", 1)[-1])
    if not path.exists():
        part = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(url, part)
        part.rename(path)
    return path


def coco(kind):
    """COCO val2017 annotations. kind: 'instances' or 'captions'. Returns the JSON path."""
    archive = download("http://images.cocodataset.org/annotations/annotations_trainval2017.zip")
    member = f"annotations/{kind}_val2017.json"
    out = CACHE / member
    if not out.exists():
        with zipfile.ZipFile(archive) as z:
            z.extract(member, CACHE)
    return out


def coco_image(file_name):
    from PIL import Image
    return Image.open(download(f"http://images.cocodataset.org/val2017/{file_name}", f"coco_{file_name}")).convert("RGB")


def save(number, slug, **payload):
    """Write results/NN-slug.json. Each notebook owns one file."""
    import transformers
    record = {"notebook": f"{number}-{slug}", "hardware": hardware(), "device": device,
              "torch": torch.__version__, "transformers": transformers.__version__, **payload}
    path = RESULTS / f"{number}-{slug}.json"
    path.write_text(json.dumps(record, indent=2, default=float) + "\n")
    return record


def figure(fig, name):
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    plt.show()
