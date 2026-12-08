# MIRAPIX

MIRAPIX turns image datasets into video-like streams for training a streaming assistant. A stream shows about 300 frames, one every 0.5, 1 or 2 seconds, with a conversation about them.

The generator places every image and every request, so it knows the frame on which each reply is due and the right answer. Real videos rarely give that exact supervision for *when* to speak. A stream is drawn from millions of annotated images, so no stream is seen twice.

## What it looks like

A stream mixes three kinds of requests:

- **Current**: a question about the frame on screen, answered at once ("What is the title of this book?").
- **Look-back**: a question about an earlier frame, named by its time, its tag or the frame before it ("What is the place at 03:38?"), answered from memory.
- **Proactive**: a standing instruction, given at the start or in the middle of the stream, answered only on the frame where it comes true ("Alert me when you see a clock on a white surface."). The assistant stays silent through a clock tower and replies when a wall clock appears.

Single images become short clips so that events happen over time: a camera pans or zooms over a photograph until the named object comes into view, a picture is replaced by an edited version, a cut-out object moves into a drawn box, scenes cross-fade or wipe. Some requests never come true, or a different event happens instead, so the model does not learn to raise an alert every time.

## In numbers

The data of the paper (Phase 1), measured with `python -m data.mirapix.scripts.stats` (see [Use](#use)):

| | |
|---|---|
| Source rows | 10.2M: FineVision questions 6.82M and captions 2.19M, COCO captions 0.57M, OmniEdit pairs 552k, OpenImages images with boxes 106k, DOCCI 9.6k |
| Stream | 140 source items, median 308 frames and 268 s |
| Conversation | 47 user turns per stream; the assistant speaks on 26% of its decisions, median 2 words per reply |
| Requests | user turns of the rendered dialogue, over 2,000 streams: 37.5% current (inline questions and polls), 15.3% look-back, 47.2% proactive (each standing instruction, the families' included) |

## How a stream is built

`MirapixDataset.__getitem__` (`dataset.py`) builds a stream from 140 draws of the sources:

1. **Draw the items.** An OmniEdit pair with probability 0.10, otherwise an OpenImages image with probability 0.15, otherwise a caption (0.55) or a FineVision question (0.45). Rows are weighted by the size of their source; documents and synthetic text are drawn less. Half of the multiple choice questions are rewritten in the layouts of common video benchmarks (`mcq.py`).
2. **Draw the pace**: one frame every 0.5, 1 or 2 s for the whole stream, at most 315 frames.
3. **Give each request a horizon** (`schedule.py`): current, look-back or proactive.
4. **Run the families** (`families/`), which add clips, events and their requests (below).
5. **Word the requests** (`wording.py`, `passes.py`): a proactive instruction names its trigger and what to reply (a codeword, a phrase of the trigger, or nothing in particular), and is given before the stream or when it starts to matter.
6. **Thin the stream**: drop some spoken units, and keep at most one assistant turn per frame.
7. **Write the dialogue** (`render.py`) and draw one of 341 system prompts (`pools/system_prompts.yaml`), or none.

Frames that show an event only in part (an object half revealed, a blended edit, a transition) carry no loss on the speak-or-silence decision, so the model is not punished for an early or a late reply on an ambiguous frame.

A stream is a pure function of `(seed, epoch, index)`, and `set_epoch` draws every stream anew for the next pass.

## Families

Each family adds one kind of event, with its own requests. The proactive ones fix the frame on which the reply is due:

| Family | The assistant replies |
|---|---|
| `camera_pan` | when a pan or zoom over a photograph reveals the named object |
| `image_diff` | when a picture is replaced by its edited version |
| `moving_object` | when a cut-out object arrives in a drawn box, or with how many times it crossed the view |
| `region_alert` | when a described region of a photograph comes into view |
| `identity_recurrence` | each time an image comes back, possibly transformed |
| `temporal_count` | on the N-th appearance of an image |
| `transform` | when a named transformation of an earlier image appears |
| `sequence` | after several described images appeared in a given order |
| `grid` | when a target image is in a named cell of a 2 x 2 grid |
| `table_tracking` | when a condition on a changing table becomes true |
| `docci_scan`, `caption_recap`, `grid_reading`, `appearance_count`, `timestamps`, `caption_order` | to questions about what was shown, where, how often, when or in which order |
| `deferred` | on the frame after a named anchor, to a rule given earlier ("on the next new image after X, describe it") |
| `sufficiency` | Yes or No: has the stream shown enough yet to say what followed an image |
| `anyres`, `scene_transition` | (no request: a large page shown as tiles, and transitions between scenes) |

A family is one module implementing the interface of `plan.py`:

```python
@register_family
class MyFamily:
    ORDER = 50                                    # families run in increasing ORDER

    def is_active(self, config: MirapixConfig) -> bool: ...   # usually: config.my_fraction > 0

    def apply(self, ctx: StreamContext, plan: StreamPlan) -> None: ...
```

`ctx` holds the frames to repaint or insert into, the schedule of questions, the configuration, the random generator of the stream (`ctx.rng`, the only source of randomness a family may use) and the sources. `plan` records what the dialogue must say: instructions, replies, the frame an instruction is due on, and times that are filled in once positions are final. The shared passes then thin and word the families' requests like the others. A family adds its settings to `MirapixConfig`.

## Data

The streams read their sources from `$MIRAGE_DATA`. Install with `--group mirapix` (included in `--group train`).

| Folder | Content | Built by |
|---|---|---|
| `finevision/` | the Hugging Face cache of `HuggingFaceM4/FineVision` and `HuggingFaceM4/COCO` (2014) | `datasets.load_dataset(<id>, <subset>, cache_dir="$MIRAGE_DATA/finevision")` for every FineVision subset, and `HuggingFaceM4/COCO` (config `2014`) |
| `openimages/` | `candidates.npz`, and the uncompressed `train_0.tar` to `train_f.tar` next to the annotation CSVs | `scripts/build_openimages_candidates.py` |
| `omniedit/` | condensed shards `train-*.parquet` | `scripts/build_omniedit_stream.py`, from `TIGER-Lab/OmniEdit-Filtered-1.2M` |
| `docci/` | `docci_descriptions.jsonlines` and `images/` | the DOCCI release, unchanged |
| `sherlock/` | `scenes.json` and `images/` | `scripts/build_sherlock_regions.py`, from the Sherlock dataset |
| `pin/` | one folder of cut-outs per LVIS class, and `index.json` | `scripts/build_pin_index.py`, from the PIN objects |

`$OMNIEDIT_RAW` and `$SHERLOCK_RAW` are the local copies of the raw datasets.

```bash
python -m data.mirapix.scripts.build_openimages_candidates --openimages_dir $MIRAGE_DATA/openimages \
    --output $MIRAGE_DATA/openimages/candidates.npz
N=$(ls $OMNIEDIT_RAW/train-*.parquet | wc -l)
for i in $(seq 0 $((N - 1))); do   # one call per raw OmniEdit shard, or one job per shard
    python -m data.mirapix.scripts.build_omniedit_stream --source_dir $OMNIEDIT_RAW \
        --dest_dir $MIRAGE_DATA/omniedit --shard $i
done
python -m data.mirapix.scripts.build_sherlock_regions $SHERLOCK_RAW $MIRAGE_DATA/sherlock
python -m data.mirapix.scripts.build_pin_index $MIRAGE_DATA/pin
```

The camera paths over DOCCI photographs ship with the code (`pools/docci_trajectories.json`; rebuild with `python -m data.mirapix.scripts.build_docci_trajectories`).

## Use

For training, `mirage.train.sources.build("mirapix", RECIPES["phase1"](backbone))` opens every source with the configuration of the paper (`MirapixConfig()`) and gives a dataset of training streams (`mirage/train/sources/mirapix.py`). To build streams directly:

```python
from data.mirapix import MirapixConfig, MirapixDataset

dataset = MirapixDataset(sources, MirapixConfig(), seed=0)   # sources: see mirage/train/sources/mirapix.py
sample = dataset[0]
```

`dataset[i]` is a `StreamSample` (`sample.py`), independent of any tokenizer:

| Field | Content |
|---|---|
| `system_prompt` | `str`, or `None` |
| `preamble` | `str` or `None`: the instructions given before the first frame, one per line |
| `frames` | a list of `StreamFrame`: an `image` (PIL, or `None`), its `time` in seconds, and its `turns` |

A `Turn` has a `role` (`"user"` or `"assistant"`), a `text`, and whether it is `supervised`. Every frame has at least one assistant turn; an empty text is a silence.

`MIRAGE_DATA=<data> python -m data.mirapix.scripts.stats --streams=300` prints statistics of the first streams (a CPU job: about an hour and 13 GB of RAM for 300 streams).
