"""GPU memory of one streaming session as the stream grows (Figure 5, memory panel).

The stream is one blank 448 px frame per second, answered on every frame as the proactive drive
does (:func:`eval.drives.run_stream`). The memory of a session depends on the size of its frames,
not on their content. Memory is the allocator peak per minute of video: the peak allocated bytes
of the GPU between the start and the end of each minute, which includes the transient peaks of
prefill and generation. The slope of the least-squares line through the per-minute peaks is the
growth per minute of video, and its intercept is the fitted peak at minute 0, weights included.

    python -m eval.memory <checkpoint or baseline> <out.json> [--minutes 60]

A baseline of :mod:`eval.baselines` is probed through its own session, in its own environment. The
allocator is read from the process that runs the model: a baseline served by another process
(AURA, through vLLM) is not measured.
"""

import json

import fire
import torch

from eval.baselines import BASELINES, load_baseline

FRAME_SIZE = 448
MIB = 2**20


def growth_per_minute(minutes: list[float], allocated: list[int]) -> tuple[float, float]:
    """The least-squares line through ``(minutes, allocated bytes)`` samples.

    :param minutes: Stream length of each sample, in minutes of video.
    :param allocated: Allocator peak of each sample, in bytes.
    :return: The slope in MiB per minute, and the intercept in MiB.
    """
    n = len(minutes)
    mean_m = sum(minutes) / n
    mean_b = sum(allocated) / n / MIB
    variance = sum((m - mean_m) ** 2 for m in minutes)
    slope = sum((m - mean_m) * (b / MIB - mean_b) for m, b in zip(minutes, allocated)) / variance
    return slope, mean_b - slope * mean_m


@torch.no_grad()
def probe(checkpoint: str, out: str, minutes: float = 60.0) -> None:
    """Write the memory of one session over ``minutes`` of stream to ``out``, as JSON.

    :param checkpoint: A MIRAGE checkpoint, as :func:`mirage.model.load_model` takes it, or the
        name of a baseline.
    :param out: The JSON file to write: the slope and intercept, and every per-minute peak.
    :param minutes: Length of the stream.
    """
    if checkpoint == "aura":
        raise ValueError(
            "AURA is served by vLLM in another process: its memory cannot be measured here"
        )
    if checkpoint in BASELINES:
        baseline = load_baseline(checkpoint)
        session = baseline.new_session("river_live")
        preprocess = baseline.vision.preprocess
    else:
        from mirage.model import load_model
        from mirage.session import StreamingSession

        model = load_model(checkpoint)
        session = StreamingSession(model)
        preprocess = model.vision.preprocess
    frame = torch.zeros((3, FRAME_SIZE, FRAME_SIZE), dtype=torch.uint8)
    sample_minutes, peaks = [], []
    for minute in range(round(minutes)):
        torch.cuda.reset_peak_memory_stats()
        for second in range(60):
            session.push_preprocessed_frame(preprocess(frame), float(minute * 60 + second))
            session.generate()
        sample_minutes.append(minute + 1)
        peaks.append(torch.cuda.max_memory_allocated())
    slope, intercept = growth_per_minute(sample_minutes, peaks)
    result = {
        "checkpoint": checkpoint,
        "mib_per_minute": slope,
        "intercept_mib": intercept,
        "samples": [[m, a / MIB] for m, a in zip(sample_minutes, peaks)],
    }
    with open(out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    fire.Fire(probe)
