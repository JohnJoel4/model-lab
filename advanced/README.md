# Advanced Model Lab

Each notebook runs independently. The table shows the checked-in CPU and GPU runs. Click **Run** for a fresh Colab session. The notebooks default to the full experiment.

| Notebook | Question | Evidence | Colab |
|---|---|---|---|
| [08-scale](08-scale.ipynb) | Qwen2.5 Instruct 0.5B / 3B / 7B on ticket routing | Measured on Tesla T4 • 16 cases • 0.5B 37.5% · 3B 93.75% · 7B 100% [data](artifacts/08-scale.json) [plot](artifacts/08-scale.svg) | [Run](https://colab.research.google.com/github/JohnJoel4/model-lab/blob/main/advanced/08-scale.ipynb) |
| [09-retrieval](09-retrieval.ipynb) | BM25 / MiniLM / BGE on support article search | Measured • 24 cases • BM25 0.667 · MiniLM 0.979 · BGE 1.000 [data](artifacts/09-retrieval.json) [plot](artifacts/09-retrieval.svg) | [Run](https://colab.research.google.com/github/JohnJoel4/model-lab/blob/main/advanced/09-retrieval.ipynb) |
| [10-context](10-context.ipynb) | Full context / BM25 top 3 on depot code lookup | Measured • 12 cases • Full context 91.7% · BM25 top 3 100.0% [data](artifacts/10-context.json) [plot](artifacts/10-context.svg) | [Run](https://colab.research.google.com/github/JohnJoel4/model-lab/blob/main/advanced/10-context.ipynb) |
| [11-reasoning](11-reasoning.ipynb) | Qwen2.5 1.5B / DeepSeek-R1-Distill-Qwen 1.5B on arithmetic | Pilot • 3 cases • Qwen2.5 0.0% · DeepSeek 0.0% [data](artifacts/11-reasoning.json) [plot](artifacts/11-reasoning.svg) | [Run](https://colab.research.google.com/github/JohnJoel4/model-lab/blob/main/advanced/11-reasoning.ipynb) |
| [12-documents](12-documents.ipynb) | SmolVLM / Qwen2-VL on synthetic invoices | Measured • 8 cases • SmolVLM 0.0% · Qwen2-VL 87.5% [data](artifacts/12-documents.json) [plot](artifacts/12-documents.svg) | [Run](https://colab.research.google.com/github/JohnJoel4/model-lab/blob/main/advanced/12-documents.ipynb) |
| [13-quantization](13-quantization.ipynb) | FP16 / INT8 / 4-bit NF4 on the same routing task as 08 | Code only • Requires NVIDIA GPU | [Run](https://colab.research.google.com/github/JohnJoel4/model-lab/blob/main/advanced/13-quantization.ipynb) |
| [14-lora](14-lora.ipynb) | Frozen Qwen2.5 0.5B / LoRA on custom queue labels | Measured • 16 cases • Frozen 0.0% · LoRA 81.3% [data](artifacts/14-lora.json) [plot](artifacts/14-lora.svg) | [Run](https://colab.research.google.com/github/JohnJoel4/model-lab/blob/main/advanced/14-lora.ipynb) |

## What changed in these runs

- In **10**, retrieval reduced the mean prompt from 2,028 to 147 tokens. Both approaches included the target record every time. Full context missed one code, while the smaller prompt returned all twelve.
- In **11**, both models used all 128 tokens on all three questions. One truncated response ended with a partial number. Treat this as an inconclusive budget test, not a comparison of reasoning quality.
- In **12**, Qwen2-VL gave the exact requested format on seven of eight images. The eighth response included the correct amount in a sentence. First-line scoring did not change either aggregate. Both 11 and 12 ran in BF16.
- In **14**, LoRA learned 13 of 16 held-out routes after four passes over 48 training tickets. The frozen model had no examples of the custom labels.

![Reciprocal rank and latency for three retrieval methods](artifacts/09-retrieval.svg)

## Reading the evidence

- **08 and 13** share the ticket fixture. Review the invalid-answer count before interpreting a low score. On the same 16 synthetic tickets, 0.5B routed 6 correctly, 3B routed 15 and 7B routed 16. All returned valid labels. Moving from 3B to 7B corrected one ticket while median latency rose from 86.7 to 153.0 ms on a Tesla T4. The sample is too small to establish a general scaling trend. The quantized run uses NF4, a four-bit codebook with FP16 computation, distinct from uniform INT4.
- **09** reports mean reciprocal rank. Rank 1 earns 1, rank 2 earns 0.5. All three methods placed the right document first on all twelve literal queries. On paraphrases, MRR was 0.334 for BM25, 0.958 for MiniLM and 1.000 for BGE. The tiny hand-authored corpus makes these diagnostic examples.
- **10** keeps the model and questions fixed. Compare retrieval recall, prompt length and exact answers to separate missing context from generation errors. All records fit in the context window.
- **11** checks both the numeric answer and the final-line format. Check token limits and parse failures before attributing a miss to arithmetic.
- **12** changes line order while holding amounts fixed. A model that always copies the bottom amount can score 50%. Results count eight images from four invoice pairs.
- **14** deliberately hides the arbitrary queue mapping from the prompt. Only the adapted model sees labelled examples. This measures learning a convention, not superiority over a prompted baseline.

## Reproduce

Use one fresh runtime per notebook. Colab supplies PyTorch and torchvision. For local use, install a matching PyTorch and torchvision pair for your hardware, then run these commands from this folder.

```bash
python -m pip install jupyterlab nbformat transformers==4.57.3 accelerate matplotlib peft==0.17.1
python check.py
jupyter lab
```

Run the install cell before importing packages. Experiment 13 additionally installs bitsandbytes 0.48.2 and requires an NVIDIA T4 or newer. For the full 7B run use a GPU with headroom above the roughly 15 GB of half-precision weights, or a CPU runtime with at least 32 GB of free RAM. Budget disk space for all weights or use separate sessions.

Set `os.environ["LAB_PILOT"] = "1"` after the setup cell for 08 (0.5B only) or 11 (three questions and 128 generated tokens instead of twelve and 256). On compatible CPUs set `os.environ["LAB_BF16"] = "1"` for 11 and 12. Defaults elsewhere are FP32 on CPU and FP16 on CUDA, except 14 which uses FP32.

Each run replaces its own JSON and SVG in the working directory's `artifacts/`. The LoRA adapter stays local. Run `python check.py` again to verify score and latency aggregates. The original seven-notebook Actions workflow does not run this folder.

The recorded CPU runs used PyTorch 2.8.0+cpu and Transformers 4.57.3 on a shared AMD EPYC host. Several jobs overlapped. Timings include contention and are illustrative only. Do not compare them across notebooks. The short synthetic tests do not estimate production performance. Checkpoint downloads use the upstream repositories named in each notebook and remain subject to their respective licenses.
