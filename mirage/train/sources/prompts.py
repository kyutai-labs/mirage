"""The system prompts of the video datasets, which are text files next to this module."""

from pathlib import Path


def prompt(name: str) -> str:
    return (Path(__file__).parent / "prompts" / f"{name}.md").read_text().strip()


def dialogue_prompt(persona: str | None = None, bindings: str = "") -> str:
    """The general guidelines of the assistant followed by its persona (the default one if none)
    and the instructions of its ``bindings``, if any."""
    persona = (persona or "").strip() or prompt("persona")
    return prompt("dialogue").format(persona=f"Persona: {persona}{bindings}").strip()
