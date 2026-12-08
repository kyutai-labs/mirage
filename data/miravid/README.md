# MIRAVID

MIRAVID turns real videos into training data for a streaming assistant: a running narration of what changes on screen, and a conversation between a user and an assistant, with every turn placed at the moment it is said. A vision-language model (Gemma-4-31B) writes both, watching the video at 8 frames per second.

The data teaches timing: right after a cut, when the event a user asked about happens, or not at all.

The annotations used to train the MIRAGE models are on Hugging Face: [kyutai/MIRAVID](https://huggingface.co/datasets/kyutai/MIRAVID). This folder has the code that makes them.

## Download

```python
from datasets import load_dataset

export = load_dataset("kyutai/MIRAVID", "export", split="train")          # training format
narrations = load_dataset("kyutai/MIRAVID", "narrations", split="train")  # narrations only
```

One record per video, with the narration and the dialogue at their times; the fields are described on the dataset page. The videos are not included. They come from LLaVA-Video-178K, and each record names its video by its path in that dataset. `python -m data.miravid.release --export=<export.jsonl> --output=<dir>` writes these files.

## What it looks like

Times are seconds from the start of the video.

**Narration** reacts to what changes, and stays silent otherwise:

```
36.62  Orange sparks fly as the knife blade makes contact with the grinding wheel.
37.12  The sparks stop as the knife is lifted.
37.62  Cut to a top-down shot of a sharpening station. The person holds the knife against
       a blue whetstone resting on a wooden base over a green water tray.
```

**Dialogues** mix questions, standing instructions and comments. A request about the future is answered when the event happens, and not before:

```
13.0  User: ping me if she actually does something with that apple
13.0  Assistant: Will do, I'll let you know if she does anything with the apple.
16.5  Assistant: She's picked up the green apple.
```

The assistant says so when the video does not show the answer:

```
20.25  User: What does the distance setting actually change?
23.875 Assistant: I'm not sure what the distance setting specifically changes, as the video
                  doesn't demonstrate its effect.
```

Each video draws its own style. Here the user writes in English and the assistant is bound to answer in Spanish:

```
4.0  User: what move is this?
4.0  Assistant: Parece que está intentando hacer una voltereta hacia atrás, pero no ha salido muy bien.
```

## How it is made

1. **Narration.** The model reads the video in windows of 32 frames (4 s) and captions each frame that shows a meaningful change: the first frame, a new scene, a camera move, or a change in content. The narration so far is fed back as text, so each video is narrated as one log.
2. **Dialogue.** Two instances of the model, a user and an assistant, talk about the video window by window, with the narration so far as context. In each window the user picks from a few behaviours (ask about the screen or the past, give or change a standing instruction, comment, or stay silent). The assistant answers, follows its standing instructions, or stays silent.

A turn only refers to what is visible at or before its time. The exception is a request about the future ("tell me when someone scores"). A separate text-only call reads the narration of the next 10 s to 5 min and writes the request with the events that answer it, so the event really happens later and the assistant reacts in the window where it happens.

Diversity is drawn per video: one of 14 user styles, an assistant persona (none, one of 8, or one written from the first frames), an optional standing instruction (from 121), and an optional style for the assistant (register, verbosity, focus, proactivity, stance, language). The pools are in `pools/` and the settings in `config.py`.

## In numbers

The data of the paper, after removing the videos of the evaluation benchmarks (`python -m data.miravid.stats <export.jsonl>` prints these counts):

| | |
|---|---|
| Source | LLaVA-Video-178K (about 80% from YouTube; also Charades, NExT-QA, ActivityNet, Ego4D, YouCook2, Perception Test) |
| Videos | 176,123 dialogues, 174,465 narrations |
| Duration | 2.7k hours, median video 30 s |
| Narration | about 44 captions per minute of video |
| Dialogue | about 7.6 user turns and 14.7 assistant replies per video |

The paper's data also has 750 counting dialogues on RepCount videos, made with a step that gives the annotator the annotated repetition times. This code does not include that step.

## Make it

```bash
uv sync --group miravid
```

`ffmpeg` and `ffprobe` must be on the `PATH` (`pixi install --frozen` provides them). Serve the model with vLLM, with images capped at 70 tokens each (the dialogue budgets its context with that number). vLLM is not in the dependency groups: install it separately.

```bash
vllm serve google/gemma-4-31B-it --tensor-parallel-size 2 --max-model-len 65536 --kv-cache-dtype fp8 \
    --async-scheduling --max-num-seqs 256 --max-num-batched-tokens 8192 --mm-encoder-tp-mode data \
    --gpu-memory-utilization 0.85 --mm-processor-kwargs '{"max_soft_tokens": 70}' --trust-remote-code
```

Then narrate, discuss and export, with `$VIDEOS` any folder of videos (searched recursively):

```bash
python -m data.miravid narrate  --videos=$VIDEOS --output=$WORK/narrations --endpoint=http://host:8000/v1
python -m data.miravid dialogue --videos=$VIDEOS --narrations=$WORK/narrations --output=$WORK/dialogues \
    --endpoint=http://host:8000/v1
python -m data.miravid export   --narrations=$WORK/narrations --dialogues=$WORK/dialogues \
    --output=$MIRAGE_DATA/miravid/export.jsonl
```

`narrate` and `dialogue` write one JSON file per video, at the same relative path as the video, `--workers` videos at a time (16 by default). Videos that already have a file are skipped and failures are logged, so rerunning a command resumes it. To split the work between jobs, give each its own folder of videos. The vLLM command above uses 2 GPUs.

## Output

**Narration**, `narrations/<video>.json`. Only the captioned frames are listed:

```json
{"video": "...", "model": "google/gemma-4-31B-it", "fps": 8.0, "duration": 61.75,
 "frames": [{"t": 0.0, "change": "first_frame", "description": "...", "t_end": null}]}
```

**Dialogue**, `dialogues/<video>.json`: the system prompt of the conversation, the draws of the video (`persona`, `user_voice`, `starter`, `bindings`) and the turns of each window. A turn is said at `t_start + t_offset`. `no_loss` marks an early answer that the video later resolves: it stays in the context but is not trained on.

```json
{"windows": [{"index": 3, "t_start": 12.0, "t_end": 16.0, "behaviour": "present.ocr_text",
              "turns": [{"role": "user", "frame": 5, "t_offset": 0.625, "text": "...", "no_loss": false}]}]}
```

**Export**, `export.jsonl`: one line per video with the narration and the dialogue turns at their absolute times, and the short system prompt used for training (see `export.py`). It stores the absolute path of each video, so keep the videos where they were annotated.

## Use in training

`mirage/train/sources/miravid.py` reads `$MIRAGE_DATA/miravid/export.jsonl` as two datasets:

- `miravid_dialogues`: the video at 1, 2 or 4 FPS (drawn per video, at most 315 frames), with the user and assistant turns at their times. The assistant is silent between its turns.
- `miravid_narration`: the video at 2 or 4 FPS, with the assistant saying each caption half a second after its time.

The videos of the evaluation benchmarks are left out (`mirage/train/sources/exclusions/llava.txt`).
