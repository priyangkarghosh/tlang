# -------------------------------------------------------------
# @file          __init__.py
# @author        Priyangkar Ghosh
# @created       2025-06-18
# @description   Initializes the tlang package
# @license       MIT
# -------------------------------------------------------------

from importlib import metadata as _metadata
from pathlib import Path as _Path

try:
    __version__ = _metadata.version('tlang')
except _metadata.PackageNotFoundError:
    __version__ = 'unknown'  # run from a checkout


def build_info() -> dict:
    """The version, the folder tlang was imported from, and whether that is its source.

    An old copy may have the same version, so the folder tells which one is running.
    """
    package_dir = _Path(__file__).parent.resolve()
    editable = 'site-packages' not in package_dir.parts
    return {
        'version': __version__,
        'package_dir': package_dir,
        'editable': editable,
    }


from .compiler.shader_manager import ShaderManager
from .compiler.shader import Shader
from .compiler.shader_group import ShaderGroup
from .compiler.struct_packer import StructPacker
from .runtime.arena import Arena
from .runtime.artifact import Bound
from .runtime.kernel import Kernel, invalidate_bindings
from .runtime.double import Double
from .runtime.graph import Graph
from .runtime.texture_views import alias
from .runtime.pipeline import Pipeline
from .runtime.prepared_draw import PreparedDraw
from .runtime.buffer import Buffer
from .runtime.buffer_layout import BufferLayout
from .runtime.list import List
from .runtime.pinned_buffer import PinnedBuffer, buffer_storage_supported
from .runtime.draw_targets import batch, screen
from .runtime.texture import Texture
from .runtime.printf_log import PrintfStream
from .frontend.interface_registry import (
    ExternConst,
    InterfaceDecl,
    InterfaceKind,
    InterfaceMember,
    UniformDecl,
    location_span,
    member_locations,
)
from .errors import (
    SourceLocation,
    TlangError,
    TlangSyntaxError,
    TlangAttributeError,
    TlangDependencyError,
    TlangBindingError,
    TlangCompileError,
    TlangLinkError,
    TlangBuildError,
)

__all__ = [
    "__version__",
    "build_info",
    "ShaderManager",
    "Shader",
    "ShaderGroup",
    "StructPacker",
    "Kernel",
    "Arena",
    "Bound",
    "invalidate_bindings",
    "Double",
    "Graph",
    "alias",
    "Pipeline",
    "PreparedDraw",
    "batch",
    "Buffer",
    "BufferLayout",
    "List",
    "Texture",
    "screen",
    "PinnedBuffer",
    "buffer_storage_supported",
    "PrintfStream",
    "ExternConst",
    "InterfaceDecl",
    "InterfaceKind",
    "InterfaceMember",
    "UniformDecl",
    "location_span",
    "member_locations",
    "SourceLocation",
    "TlangError",
    "TlangSyntaxError",
    "TlangAttributeError",
    "TlangDependencyError",
    "TlangBindingError",
    "TlangCompileError",
    "TlangLinkError",
    "TlangBuildError",
]
