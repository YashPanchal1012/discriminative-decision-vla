"""System 2: the vision-language model (task planning, per-step perception, object grounding, setup B's moves)."""
from collections import Counter
from typing import Optional

from .mock import MockVLM
from .remote import RemoteVLM


class CountingVLM:
    """Wraps a VLM and counts its calls, so every episode can report how often it waited on the VLM."""

    def __init__(self, vlm):
        self.inner = vlm
        self.calls: Counter = Counter()

    @property
    def model_id(self):
        return self.inner.model_id

    def health(self):
        return self.inner.health()

    def plan_task(self, *args, **kwargs):
        self.calls["plan"] += 1
        return self.inner.plan_task(*args, **kwargs)

    def perceive(self, *args, **kwargs):
        self.calls["perceive"] += 1
        return self.inner.perceive(*args, **kwargs)

    def choose_move(self, *args, **kwargs):
        self.calls["move"] += 1
        return self.inner.choose_move(*args, **kwargs)

    def ground(self, *args, **kwargs):
        self.calls["ground"] += 1
        return self.inner.ground(*args, **kwargs)


def make_vlm(kind: str, url: Optional[str] = None):
    """kind: "remote" (the server in colab/), "mock" (offline stand-in) or "none"."""
    if kind == "remote":
        return RemoteVLM(url)
    if kind == "mock":
        return MockVLM()
    if kind == "none":
        return None
    raise ValueError(f"unknown VLM kind {kind!r} (expected remote, mock or none)")


__all__ = ["CountingVLM", "MockVLM", "RemoteVLM", "make_vlm"]
