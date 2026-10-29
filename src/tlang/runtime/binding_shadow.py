# -------------------------------------------------------------
# @file          binding_shadow.py
# @description   Per-context shadow of GL's shader-storage binding table, and the death epoch
#                that tells kernels when a recorded temp handle may have been freed.
# @license       MIT
# -------------------------------------------------------------

from typing import Any


class BindingShadow:
    """What tlang last wrote into one context's SSBO binding table.

    `slots` maps a binding index to `(raw buffer, offset, effective size)`. `gen` is the
    `ssbo_table_generation` right after tlang's own last write; any other bump of that counter
    (a raw bind someone announced, another tlang path that does not maintain the shadow) makes
    `gen` stale, and the next user clears `slots` before trusting them.
    """
    __slots__ = ('slots', 'gen')

    def __init__(self) -> None:
        self.slots: dict[int, tuple[Any, int, int]] = {}
        self.gen: int = -1


_shadows: dict[int, BindingShadow] = {}

# Bumped whenever a TempHandle is killed. A kernel that holds temp handles re-checks their
# liveness only when this has moved since its last check.
death_epoch = [0]


def shadow_for(ctx: Any) -> BindingShadow:
    shadow = _shadows.get(id(ctx))
    if shadow is None: shadow = _shadows[id(ctx)] = BindingShadow()
    return shadow


def forget_buffer(raw: Any) -> None:
    """Drop every shadow entry that names `raw`; called where tlang releases a buffer."""
    for shadow in _shadows.values():
        stale = [i for i, entry in shadow.slots.items() if entry[0] is raw]
        for i in stale: del shadow.slots[i]


def forget_all(ctx: Any = None) -> None:
    for key, shadow in _shadows.items():
        if ctx is None or key == id(ctx): shadow.slots.clear()
