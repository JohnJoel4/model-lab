# Model Lab

Fourteen comparisons of pretrained AI models. Start with the seven [original results](#results) or explore the [advanced notebooks](advanced/) on model size, retrieval, reasoning, document extraction, quantization and LoRA. The advanced index separates measured results from partial runs and GPU requirements.

**[Explore the results](https://www.johnmota.com/model-lab)** · **[Read the articles](https://www.johnmota.com/blogs)** · **[Portfolio](https://www.johnmota.com)**

Built by [John Joel Mota](https://www.johnmota.com), Senior AI Software Engineer.

![Dot plot: SAM's own mask choice averages 0.43 overlap with human outlines; taking its largest mask averages 0.82](figures/03-segmentation-accuracy.png)

*The most useful surprise: given one click on a person, SAM's top-rated mask often covers only part of them. Taking its **largest** mask instead moves the average overlap from 0.43 to 0.82.*

## Results

| Notebook | Models | What happened | Explore |
|---|---|---|---|
| [Classification](notebooks/01-classification.ipynb) | ResNet-50 vs ViT-B/16 | A tie: 81.6% vs 81.4% on 500 photos. Both call 22 of 50 cassette players a “tape player”. | [Results](https://www.johnmota.com/model-lab/compare/resnet-50-vs-vit) · [Article](https://www.johnmota.com/blogs/resnet-50-vs-vision-transformer-tested) · [Colab](https://colab.research.google.com/github/JohnJoel4/model-lab/blob/main/notebooks/01-classification.ipynb) |
| [Detection](notebooks/02-detection.ipynb) | YOLOv8 Nano vs Faster R-CNN | mAP 0.46 vs 0.47 on 100 photos, with YOLO about 58× faster. It falls behind on small objects. | [Results](https://www.johnmota.com/model-lab/compare/yolov8-nano-vs-faster-r-cnn) · [Article](https://www.johnmota.com/blogs/yolov8-nano-vs-faster-r-cnn-tested) · [Colab](https://colab.research.google.com/github/JohnJoel4/model-lab/blob/main/notebooks/02-detection.ipynb) |
| [Segmentation](notebooks/03-segmentation.ipynb) | SAM vs Mask R-CNN | Overlap 0.43 vs 0.84 on 40 people. SAM reaches 0.82 if you take its largest mask. | [Results](https://www.johnmota.com/model-lab/compare/sam-vs-mask-r-cnn) · [Article](https://www.johnmota.com/blogs/sam-best-mask-is-often-the-wrong-one) · [Colab](https://colab.research.google.com/github/JohnJoel4/model-lab/blob/main/notebooks/03-segmentation.ipynb) |
| [Depth](notebooks/04-depth.ipynb) | MiDaS vs Depth Anything V2 | Median error 1.8 px vs 1.2 px on one scene with measured depth. | [Results](https://www.johnmota.com/model-lab/compare/midas-vs-depth-anything) · [Article](https://www.johnmota.com/blogs/midas-vs-depth-anything-v2-tested) · [Colab](https://colab.research.google.com/github/JohnJoel4/model-lab/blob/main/notebooks/04-depth.ipynb) |
| [Vision language](notebooks/05-vision-language.ipynb) | CLIP vs BLIP | CLIP finds the right caption among 100 for 82% of photos. BLIP's captions are fluent but often vague. | [Results](https://www.johnmota.com/model-lab/compare/clip-vs-blip) · [Article](https://www.johnmota.com/blogs/clip-vs-blip-explained-with-tests) · [Colab](https://colab.research.google.com/github/JohnJoel4/model-lab/blob/main/notebooks/05-vision-language.ipynb) |
| [Speech](notebooks/06-speech.ipynb) | Whisper Tiny vs Wav2Vec2 | Word error rate 11.8% vs 5.5% on 73 clips. Wav2Vec2 is on home ground. | [Results](https://www.johnmota.com/model-lab/compare/whisper-vs-wav2vec2) · [Article](https://www.johnmota.com/blogs/whisper-vs-wav2vec2-tested) · [Colab](https://colab.research.google.com/github/JohnJoel4/model-lab/blob/main/notebooks/06-speech.ipynb) |
| [Generation](notebooks/07-generation.ipynb) | SD 1.5 vs SDXL | Same prompt and seed. SDXL adds detail and takes about 7× longer. Neither draws both boats. | [Results](https://www.johnmota.com/model-lab/compare/stable-diffusion-vs-sdxl) · [Article](https://www.johnmota.com/blogs/stable-diffusion-vs-sdxl-same-prompt) · [Colab](https://colab.research.google.com/github/JohnJoel4/model-lab/blob/main/notebooks/07-generation.ipynb) |

The numbers behind every row are in [`results/`](results), and every chart is in [`figures/`](figures).

## How the original seven tests were kept fair

- **Fixed samples.** COCO photos are taken in ID order, never picked by hand.
- **No training photos.** Imagenette's validation split contains ImageNet *training* images. Only files from the real ImageNet validation set are used.
- **Uncertainty shown.** Classification, segmentation, caption matching and speech scores carry a 95% interval.
- **Speed is compared inside one run only.** Cloud machines differ, so do not compare milliseconds between notebooks.
- **Run from scratch.** GitHub Actions executes each notebook on a clean machine and commits what came out.

## Run it yourself

For the original seven, open a notebook in Colab from the table or run locally:

```bash
git clone https://github.com/JohnJoel4/model-lab && cd model-lab
pip install torch torchvision -r requirements.txt jupyter
jupyter lab notebooks/
```

The first run downloads model weights and test photos. The original seven work without a GPU. `07-generation` is much faster with one: on a CPU it took about 18 minutes of drawing time and needs 16 GB of memory.

## What is here

| Path | What it is |
|---|---|
| `advanced/` | Experiments 08–14, with separate setup and measured results |
| `notebooks/` | The seven comparisons, with their outputs saved |
| `lab.py` | Shared timing, intervals, chart style and data download |
| `scripts/build_notebooks.py` | Source of the notebooks: edit here, then run it |
| `examples/` | The short code samples from the articles, ready to run |
| `results/`, `figures/` | What the last clean run produced |
| `archive/resnet-50/` | The single-model ResNet-50 experiment this repository started as |

## Limits

These are small, honest tests, not leaderboards. Samples range from one scene to 500 photos, everything ran on a CPU, and no model was trained or tuned here. Several models are tested on the kind of data they were trained on; each notebook says so where it applies.

## More of my work

- [Projects](https://www.johnmota.com/projects): AI products, full-stack platforms and computer vision work
- [context-or-capability](https://github.com/JohnJoel4/context-or-capability): does better context beat a bigger model?
- [llm-judge-confidence-flip](https://github.com/JohnJoel4/llm-judge-confidence-flip): do AI judges reward answers that sound confident?
- [Get in touch](https://www.johnmota.com/contact)

## Credits

Models: torchvision, Google, Ultralytics, Meta AI, Intel, Depth Anything, OpenAI, Salesforce, Stability AI and the Stable Diffusion community, each under its own licence. Photos and data: [COCO](https://cocodataset.org) (photos belong to their Flickr authors), [Imagenette](https://github.com/fastai/imagenette), [LibriSpeech](https://www.openslr.org/12), [Middlebury Stereo](https://vision.middlebury.edu/stereo/data/), NASA and scikit-image.

The code in this repository is under the [MIT licence](LICENSE). Note that Ultralytics YOLO is AGPL-3.0.
