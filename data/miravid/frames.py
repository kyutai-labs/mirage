"""Decoding a video into the frames shown to the annotator."""

import base64
import subprocess
from pathlib import Path


def video_duration(video: Path) -> float:
    """Duration of a video in seconds."""
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration"]
        + ["-of", "default=noprint_wrappers=1:nokey=1", str(video)]
    )
    return float(out)


def long_edge_scale(max_edge_px: int) -> str:
    """ffmpeg filter capping the longest side, without upscaling."""
    n = max_edge_px
    return f"scale='if(gt(iw,ih),min(iw,{n}),-2)':'if(gt(iw,ih),-2,min(ih,{n}))'"


def width_scale(width_px: int) -> str:
    """ffmpeg filter fixing the width."""
    return f"scale={width_px}:-2"


def extract_frames(video: Path, fps: float, scale: str, out_dir: Path) -> list[Path]:
    """JPEG frames of the whole video at ``fps``; frame ``i`` is at time ``i / fps``.

    :param scale: ffmpeg scale filter, see :func:`long_edge_scale` and :func:`width_scale`.
    :param out_dir: Existing directory to write the frames to.
    """
    pattern = str(out_dir / "frame_%05d.jpg")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video)]
        + ["-vf", f"fps={fps},{scale}", "-q:v", "2", pattern],
        check=True,
    )
    return sorted(out_dir.glob("frame_*.jpg"))


def image_part(frame: Path) -> dict:
    """A frame as an image part of an OpenAI chat message."""
    data = base64.b64encode(frame.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}
