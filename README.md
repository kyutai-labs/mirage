# MIRAGE

<img align="right" src="docs/assets/mirage_logo.png" width="150" alt="MIRAGE logo">

**Streaming video models that decide on every frame whether to reply or stay silent.**

### **[▶ Try the live demo](https://mirage.kyutai.org)** · **[Project page](https://kyutai.org/mirage)**

[Paper](https://arxiv.org/abs/2612.11602) · [Blog post](https://kyutai.org/blog/2026-12-08-mirage) · [Models](https://huggingface.co/collections/kyutai/mirage) · [MIRAVID data](https://huggingface.co/datasets/kyutai/MIRAVID)

<p align="center"><a href="https://kyutai.org/blog/2026-12-08-mirage"><img src="docs/assets/demo_lamp_orchid.gif" width="300" alt="MIRAGE demo: the model is asked to say when a lamp turns off, says so when it does, then describes the street outside and recalls when it saw it"></a><br><em>Recorded with the <a href="https://mirage.kyutai.org">live demo</a> (MIRAGE-Qwen3.5-9B-demo). More demos in the <a href="https://kyutai.org/blog/2026-12-08-mirage">blog post</a>.</em></p>

MIRAGE (**M**ultimodal **I**nteractive **R**eal-time **A**ssistants from **G**enerated **E**pisodes) is a family of seven streaming video models, from 0.8B to 9B parameters. They watch a live video one frame per second and talk with a user who can write at any time. On every frame, the model decides whether to speak, and if so, what to say.

Ask it to tell you when your bus arrives, and it stays silent through every other bus and speaks up when yours is there. Ask it ten minutes later about the pharmacy you walked past, and it recalls the sign from hundreds of frames ago.

This repository has the inference and training code, the two synthetic data pipelines, and the evaluation protocol. The weights are on Hugging Face.

## Main findings

- **Synthetic streams teach the model when to speak.** MIRAPIX and MIRAVID give every reply the exact frame on which it is due. Training on them first raises the proactive score of every backbone, by 4.1 points for the 9B up to 16.1 for the 0.8B (Table 2 of the paper).
- **Memory stays small on long streams.** Frames are read through cross-attention and never enter the KV cache, which grows by about 21 MiB per minute of video, against about 570 MiB for MMDuet2 (image tokens in the context) and 650 MiB for MOSS-VL (cross-attention to all past frames). Both run out of memory on long streams.
- **Past frames are remembered through text.** The timestamps, frame tags and replies written after each frame carry what the model saw. Masking the tags of past frames sharply reduces temporal grounding (Table 3).
- **Best average on all three task groups among the models we compare**, with one checkpoint and one system prompt. Proactive: 51.9 for MIRAGE-Qwen3.5-9B against 37.2 for the best baseline (MOSS-VL-Realtime, 11B). Video QA: 71.1 against 65.7 (AURA, 8B). Grounding: 55.4 for MIRAGE-Qwen3.5-4B against 17.3. Even the 0.8B model (40.3 proactive) scores above every baseline, which have 4 to 13 times more parameters.

## Install

```bash
pixi install --frozen   # ffmpeg for torchcodec, CUDA toolkit
pixi run --frozen uv sync --frozen --inexact --group eval --group qwen3_5 --group sweeps
```

The groups are `qwen3_5` (Gated DeltaNet kernels, only for Qwen3.5 models), `eval`, `train`, `sweeps` (Slurm launcher) and `miravid` (see [data/miravid](data/miravid/README.md)). Run every command below through `pixi run --frozen uv run --no-sync`. For training, sync `--group train` as well.

## Quick start

```python
from torchcodec.decoders import VideoDecoder
from mirage.model import load_model
from mirage.session import StreamingSession

model = load_model("kyutai/mirage-Qwen3.5-4B")
session = StreamingSession(model)  # with the model's default system prompt
video = VideoDecoder("video.mp4")
for t in range(int(video.metadata.duration_seconds)):  # 1 frame per second
    session.push_frame(video.get_frame_played_at(t).data, t)
    if t == 3:
        session.push_user("Tell me when a dog appears.")
    reply = session.generate()  # "" when the model stays silent
    if reply:
        print(f"{t:4d}s {reply}")
```

`load_model` takes a Hugging Face repo id (the seven released models are listed below) or a local checkpoint directory. A repo is downloaded to the Hugging Face cache on first use.

To ask a question about the video so far and get an answer right away, push it with the latest frame and call `session.generate(forbid_silence=True)`.

## Models

| Model | Proactive | Video QA | Grounding |
|---|---|---|---|
| [MIRAGE-Qwen3.5-0.8B](https://huggingface.co/kyutai/mirage-Qwen3.5-0.8B) | 40.3 | 59.1 | 42.6 |
| [MIRAGE-LFM2.5-VL-1.6B](https://huggingface.co/kyutai/mirage-LFM2.5-VL-1.6B) | 33.5 | 55.7 | 26.5 |
| [MIRAGE-LFM3-VL-2B](https://huggingface.co/kyutai/mirage-LFM3-VL-2B) | 39.4 | 61.5 | 47.8 |
| [MIRAGE-Qwen2.5-VL-3B](https://huggingface.co/kyutai/mirage-Qwen2.5-VL-3B) | 42.6 | 63.1 | 46.6 |
| [MIRAGE-Qwen2.5-VL-7B](https://huggingface.co/kyutai/mirage-Qwen2.5-VL-7B) | 42.1 | 65.3 | 40.3 |
| [MIRAGE-Qwen3.5-4B](https://huggingface.co/kyutai/mirage-Qwen3.5-4B) | 51.3 | 67.9 | **55.4** |
| [MIRAGE-Qwen3.5-9B](https://huggingface.co/kyutai/mirage-Qwen3.5-9B) | **51.9** | **71.1** | 52.3 |

We also release [MIRAGE-Qwen3.5-9B-demo](https://huggingface.co/kyutai/mirage-Qwen3.5-9B-demo), the 9B model mixed with 10% of the base Qwen3.5-9B weights, which runs the [live demo](https://mirage.kyutai.org). In our probes it answers more world-knowledge questions correctly (86% against 57%) with little change on the streaming benchmarks. It is not one of the paper's models.

The streaming baselines under the same protocol:

| Baseline | Size | Proactive | Video QA | Grounding |
|---|---|---|---|---|
| MOSS-VL-Realtime | 11B | 37.2 | 64.3 | 17.3 |
| AURA | 8B | 30.1 | 65.7 | 7.9 |
| OneStreamer | 4B | 34.1 | 60.4 | 11.3 |
| MMDuet2 | 3B | 26.0 | 59.4 | 7.4 |

Each score is the mean over several benchmarks (Table 1 of the paper, also in `eval/paper_table1.csv`):

- **Proactive**: does the model reply at the right moment to a request made earlier? StreamingBench proactive, RIVER-Pro-Instant, OmniMMI PA, ProactiveVideoQA.
- **Video QA**: does it understand and remember what it watched? NExT-QA, PerceptionTest, MVBench, Video-MME, LongVideoBench, MLVU, StreamingBench real-time and sequential.
- **Grounding**: can it say when something happened? Charades-STA, ActivityNet Captions and QVHighlights, as re-annotated by TimeLens (R@0.5).

## How it works

### One frame at a time

Most streaming models insert the image tokens of every frame into the text, so the context grows with every second of video. MIRAGE builds on [CASA](https://kyutai.org/casa/) instead: a short window of text tokens after each frame reads that frame through cross-attention, which runs in parallel with self-attention. The model then writes a speak or silence token, and a reply if it speaks.

Image tokens never enter the KV cache. What the model remembers lives in text: the timestamps and frame tags, its speak and silence decisions, and its replies. Each of these tokens has read its frame, so a question at 0:40 about a car seen at 0:09 is answered from the tokens of frame 0:09. Memory grows by about 21 MiB per minute of video, against about 570 MiB for MMDuet2 and 650 MiB for MOSS-VL (Figure 5 of the paper). To measure a MIRAGE model, run `python -m eval.memory <checkpoint> <out.json>`.

The models are in `mirage/`: `model.py` loads a checkpoint, `session.py` runs a stream, `stream.py` and `vision.py` build the inputs, and `models/` holds the four backbones.

### Two synthetic data pipelines

- **[MIRAPIX](data/mirapix/README.md)** builds image streams of about 300 frames from image-text datasets. It adds pans, zooms, edits and cross-fades, and asks about the current frame, about earlier frames, and proactive requests that wait for a clue. Some requests never come true, so the model does not learn to always raise an alert. The generator places every image and request, so it knows the exact frame on which each reply is due.
- **[MIRAVID](data/miravid/README.md)** annotates 176k real videos (2.7k hours, mostly LLaVA-Video-178K) with a VLM (Gemma-4-31B). It narrates each video, then simulates a user and an assistant who talk about it window by window. Requests about future events are written by a call that reads ahead, so the event really happens later.

### A three-phase recipe

| Phase | Data | What it teaches |
|---|---|---|
| 0 | FineVision and LLaVA-OneVision-1.5 images | read images through cross-attention |
| 1 | MIRAPIX 55%, MIRAVID dialogues 30%, MIRAVID narrations 15% | when to speak, and what to remember |
| 2 | OneStreamer 50%, MIRAVID dialogues 25%, LLaVA-Video-178K 15%, CLEVRER 5%, TimeLens 5% | real videos and real tasks |

Every frame ends in a speak or silence token, and silence is far more common than speech. Phase 1 mines the hard silences and Phase 2 down-weights the silences that follow a reply (`mirage/losses.py`), so the model does not collapse to "always silent".

## Evaluation

All models, ours and the baselines, are evaluated the way they would be deployed:

- **One model**: one checkpoint and one system prompt for every benchmark.
- **One input format**: every video is streamed at 1 FPS, at most 448² pixels per frame, with no limit on the number of frames.
- **Strict timing**: user turns arrive at their annotated times. A reply is stamped on the whole second of the frame it answers, and the frame shown at second `t` is the one played at `t`. A proactive reply counts only inside a short window around the event. This is stricter than the official RIVER scorer, under which a model that never replies scores 68.6. Questions about the video are asked on the last frame streamed.

```bash
python -m eval.run_cell --cell nextqa_mc --checkpoint kyutai/mirage-Qwen3.5-4B --out_dir runs/nextqa \
    --data_dir <annotations>
```

A cell is a query file of `eval/queries/` and a scorer of `eval/score/`. `run_cell` generates on all 8 GPUs of the node, then scores. `python sweeps/evaluate.py filter cell = nextqa_mc submit` runs the cell for all models on a Slurm cluster with [launcheon](https://github.com/kyutai-labs/launcheon), one 8-GPU node per (model, cell). `python sweeps/evaluate.py table` collects the scores into Table 1. The environment variables of the sweep are listed in the header of `sweeps/evaluate.py`.

- The annotations the scorers read are laid out as described in `eval/score/__init__.py`. List the folder of each benchmark's videos in `eval/videos.toml`, or pass another file with `--videos`.
- ProactiveVideoQA is scored by an LLM judge (Qwen3-32B through OpenRouter, key in `OPENROUTER_API_KEY`). The judge samples, so the paper's verdicts are replayed from `eval/judge_cache/` and only new requests reach the judge.
- Baselines: `MIRAGE_BASELINE=<moss_vl_rt|aura|mmduet2|onestreamer> python sweeps/evaluate.py submit`. Each baseline has its own environment, `eval/baselines/<name>.requirements.txt`, selected with `MIRAGE_PYTHON`. AURA, MMDuet2 and OneStreamer also need a clone of the authors' code, given by `MIRAGE_AURA_REPO`, `MMDUET2_HARNESS` and `ONESTREAMER_HARNESS`.

## Training

```bash
python -m mirage.train.init qwen3_5_4b init/qwen3_5_4b --system_prompt "<system prompt>"
MIRAGE_PHASE=phase0 MIRAGE_INIT=init MIRAGE_DATA=<data> python sweeps/train.py filter backbone = qwen3_5_4b submit
```

Use the `system_prompt` of a released checkpoint's `mirage.json`. Each run takes 2 nodes of 8 GPUs. Phase 0 starts from the backbone's Hugging Face weights, and each later phase from the last checkpoint of the one before (`$MIRAGE_INIT/<backbone>`). Runs go to `$MIRAGE_RUNS`. To run a phase without Slurm, use `MIRAGE_DATA=<data> deepspeed --module mirage.train phase1 --backbone qwen3_5_4b --init <checkpoint> --output_dir <dir>`. The recipes are in `mirage/train/recipes.py`.

The datasets of the paper are read from `$MIRAGE_DATA`; its layout is in `mirage/train/sources/__init__.py`. The videos of the evaluation benchmarks are left out of training (`mirage/train/sources/exclusions/`). To train on your own data, write a function `build(name, recipe)` that returns a dataset of `mirage.train.render.Stream` and set `MIRAGE_DATASETS=<module:function>`.

## Reproducing the paper

[docs/reproduction.md](docs/reproduction.md) compares this code with the code that trained the paper's models: logits, evaluation scores of the released checkpoints, and retraining.

## Repository layout

`mirage/` (models, inference, training), `eval/` (streams, query files, scorers, baselines), `data/` (the two pipelines), `sweeps/` (launcheon sweeps), `scripts/` (checkpoint conversion).

## Citation

```bibtex
@article{mirage2026,
  title   = {MIRAGE: Unlocking Proactive Video Understanding from Image Streams},
  author  = {B{\"o}hle, Moritz and Ben Younes, Hedi and Chafik, Hala and Royer, Am{\'e}lie},
  journal = {arXiv preprint arXiv:2612.11602},
  year    = {2026}
}
```

## License

The code is released under the [MIT license](LICENSE). The model weights and the MIRAVID annotations have their own licenses, given on their Hugging Face pages.
