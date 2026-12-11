# -------------------------------------------------------------
# @file          draw_state.py
# @description   How a program draws, besides its stages.
# @license       MIT
# -------------------------------------------------------------

from dataclasses import dataclass


@dataclass(frozen=True)
class DrawState:
    """The settings of a `[program(...)]`."""
    shape: str = 'triangles'
    blend: str = 'off'
    depth: str = 'off'


# what each setting may be, its default first
DRAW_CHOICES = {
    'shape': ('triangles', 'triangle_strip', 'triangle_fan', 'lines', 'line_strip', 'points'),
    # `over` is for colours already multiplied by their alpha
    'blend': ('off', 'over', 'alpha', 'add'),
    # whether what is nearer replaces what is there, or what is further
    'depth': ('off', 'less', 'less_equal', 'greater', 'greater_equal'),
}
