# Query files

One file per cell of `eval/cells.py`, except StreamingBench proactive, which is built from the benchmark's own annotations. Each line is one query, in the format described in `eval/streams.py`.

## Videos

The `video_path` of a query (and the `frames_dir` of the MVBench queries, which are folders of frames) is relative to the videos folder of its benchmark. `eval/videos.toml` maps each benchmark to that folder. Replace its placeholders with the paths of your copies, or write your own file and pass it with `--videos` (`python -m eval.run_cell`, `python -m eval.generate`) or `MIRAGE_VIDEOS` (`sweeps/evaluate.py`). A cell whose entry is a placeholder or a missing folder stops with an error before it starts. The `benchmark` of each cell in `eval/cells.py` names its entry.

| Entry | Cells | Example `video_path` |
| --- | --- | --- |
| `activitynet` | `activitynet` | `v_--1DO2V4K74.mp4` |
| `charades` | `charades` | `00607.mp4` |
| `longvideobench` | `longvideobench` | `86CxyhFV9MI.mp4` |
| `mlvu` | `mlvu` | `2_needle/needle_32.mp4` |
| `mvbench` | `mvbench` | `ssv2_video/166583.webm` |
| `nextqa` | `nextqa_mc` | `2574374895.mp4` |
| `omnimmi` | `omnimmi_pa` | `x4kKIm8WWOA_360.0_510.0.mp4` |
| `perceptiontest` | `perceptiontest` | `video_10909.mp4` |
| `proactivevideoqa` | `pvqa_{web,ego,tv,vad}` | `VAD/videos/Abuse028_x264.mp4` |
| `qvhighlights` | `qvhighlights` | `-4Mlqc7PbZY_210.0_360.0.mp4` |
| `river` | `river_*` | `-RUFxvbnGNU.mp4` |
| `streamingbench` | `sb_real`, `sb_sqa`, `sb_proactive` | `sample_100_real.mp4` |
| `videomme` | `videomme_*` | `TGom0uiW130.mp4` |

## Image benchmarks

`countbenchqa`, `ai2d`, `chartqa`, `ocrbench`, `realworldqa` and `textvqa` have no videos. A query gives the row (`image`) of the Hugging Face dataset of the cell (`images` in `eval/cells.py`) and the question. These cells need no entry in `eval/videos.toml`.
