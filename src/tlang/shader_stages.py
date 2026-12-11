# -------------------------------------------------------------
# @file          shader_stages.py
# @author        Priyangkar Ghosh
# @created       2025-06-10
# @description   Enum for the different types/stages of shader
# @license       MIT
# -------------------------------------------------------------

from enum import Enum


class ShaderStage(str, Enum):
    VERT = 'vert'
    FRAG = 'frag'
    GEOM = 'geom'
    COMP = 'comp'
    TESC = 'tesc'
    TESE = 'tese'

    @classmethod
    def from_token(cls, token: str) -> 'ShaderStage':
        try: return _SHADER_STAGE_ALIASES[token.lower()]
        except KeyError as exc:
            valid = ", ".join(sorted(_SHADER_STAGE_ALIASES))
            raise ValueError(
                f"Unknown shader stage '{token}'. Expected one of: {valid}"
            ) from exc


_SHADER_STAGE_ALIASES: dict[str, ShaderStage] = {
    # vertex
    "vert":        ShaderStage.VERT,
    "vertex":      ShaderStage.VERT,
    # fragment
    "frag":        ShaderStage.FRAG,
    "fragment":    ShaderStage.FRAG,
    # geometry
    "geom":        ShaderStage.GEOM,
    "geometry":    ShaderStage.GEOM,
    # compute
    "comp":        ShaderStage.COMP,
    "compute":     ShaderStage.COMP,
    # tessellation control
    "tesc":        ShaderStage.TESC,
    "tess_control":ShaderStage.TESC,
    # tessellation evaluation
    "tese":        ShaderStage.TESE,
    "tess_eval":   ShaderStage.TESE,
}