"""Loading of the prompts and the pools, which are data files next to the code."""

from pathlib import Path

import yaml

PROMPTS = Path(__file__).parent / "prompts"
POOLS = Path(__file__).parent / "pools"


def prompt(name: str) -> str:
    """Text of a file of ``prompts/``, without trailing newlines for the short fragments."""
    text = (PROMPTS / name).read_text()
    return text.rstrip("\n") if name.endswith(".txt") else text


def prompt_yaml(name: str) -> dict[str, str]:
    """Entries of a YAML file of ``prompts/``."""
    return yaml.safe_load((PROMPTS / name).read_text())
