"""Placement for Flash-Next's unpacked backbone on one or two cards (ADR-0023)."""

from collections.abc import Callable

from engine.api.interface import SplitKind
from engine.models import qwen_family
from engine.models.qwen4exp.tensors import FileTensor
from engine.models.qwen_family import backbone_split as split_of


def bytes_per_card(t: FileTensor, cards: int = 2, split: Callable[[str], SplitKind] = split_of) -> int:
    """The weight bytes of tensor `t` on one of `cards`, excluding the expert cache, under placement rule `split`."""
    return qwen_family.bytes_per_card(t, cards, split)
