# -------------------------------------------------------------
# @file          shader_stages.py
# @author        Priyangkar Ghosh
# @created       2025-06-10
# @description   The stages of a shader, by the names of their attributes.
# @license       MIT
# -------------------------------------------------------------

from enum import Enum


class ShaderStage(str, Enum):
    VERT = 'vertex'
    FRAG = 'fragment'
    GEOM = 'geometry'
    COMP = 'compute'
    TESC = 'tess_control'
    TESE = 'tess_eval'
