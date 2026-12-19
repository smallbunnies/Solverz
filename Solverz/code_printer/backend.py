"""Which build of a numerical model ``made_numerical`` returns by default.

``'inline'``, the default, compiles the printed code in the running process;
``'module'`` renders a Python module with Numba kernels, cached on disk by the
structure of the model. External build backends (for example ``'Solarz'``) can
register programmatically via :func:`register_build_backend` or advertise
themselves via the ``solverz.build_backend`` ``importlib.metadata`` entry-point
group, which is scanned lazily on demand.

The choice can be made for the rest of the script (:func:`set_backend`), for a
block (the :class:`backend` context manager), or per call
(``made_numerical(..., backend=...)`` / ``module_printer(..., backend=...)``),
and the default is read at import from ``SOLVERZ_BACKEND``. A ``ContextVar``
keeps the selection thread- and async-safe, the way the linear solver selection
is kept.
"""
from __future__ import annotations

import contextvars
import importlib.metadata
import os
import warnings
from typing import Any, Protocol, runtime_checkable

_ENTRY_POINT_GROUP = 'solverz.build_backend'
_BUILTIN_BACKENDS = frozenset(('module', 'inline'))


@runtime_checkable
class BuildBackend(Protocol):
    """Protocol for a pluggable numerical model build backend.

    Required members:
      - ``name``: canonical backend identifier (normalized case-insensitively).
      - ``build(eqs, y, *, sparse=True, output_code=False, make_hvp=False,
        name=None, directory=None, jit=True, cse=True,
        shared_intermediates=True)``: build and return an ``nAE``/``nFDAE``/``nDAE``
        (or ``(num, code)`` when ``output_code=True``). Note the pre-``FormJac``
        contract: ``eqs`` arrives from ``Model.create_instance()`` with
        ``eqs.a``, ``eqs.var_address``, ``eqs.EQNs``, ``eqs.PARAM``, and
        ``eqs.M`` (property on ``DAE``) ready, while ``eqs.FormJac(y)`` has not
        yet run (so ``eqs.jac.blocks`` is empty).

    Optional members recognized by Solverz:
      - ``is_available() -> bool``: runtime availability probe (defaults to ``True``).
      - ``render_module(mdl, variables, name, *, lang='python', directory=None,
        jit=True, make_hvp=False, cse=True, shared_intermediates=True)``:
        delegation target for :class:`Solverz.code_printer.make_module.module_printer`.
    """

    name: str

    def build(
        self,
        eqs,
        y,
        *,
        sparse: bool = True,
        output_code: bool = False,
        make_hvp: bool = False,
        name: str | None = None,
        directory: str | None = None,
        jit: bool = True,
        cse: bool = True,
        shared_intermediates: bool = True,
    ):
        ...


class _InlineBuildBackend:
    """Built-in in-process Python code-generation backend."""

    name = 'inline'

    def is_available(self) -> bool:
        return True

    def build(
        self,
        eqs,
        y,
        *,
        sparse: bool = True,
        output_code: bool = False,
        make_hvp: bool = False,
        name: str | None = None,
        directory: str | None = None,
        jit: bool = True,
        cse: bool = True,
        shared_intermediates: bool = True,
    ):
        if getattr(eqs, 'device_blocks', None):
            eqs = eqs.expand_device_blocks(y)
        from Solverz.code_printer.python.inline.inline_printer import (
            made_numerical as _made_numerical_inline,
        )
        return _made_numerical_inline(
            eqs, y, sparse=sparse, output_code=output_code, make_hvp=make_hvp, cse=cse
        )


class _ModuleBuildBackend:
    """Built-in cached Python/Numba module backend."""

    name = 'module'

    def is_available(self) -> bool:
        return True

    def build(
        self,
        eqs,
        y,
        *,
        sparse: bool = True,
        output_code: bool = False,
        make_hvp: bool = False,
        name: str | None = None,
        directory: str | None = None,
        jit: bool = True,
        cse: bool = True,
        shared_intermediates: bool = True,
    ):
        if getattr(eqs, 'device_blocks', None):
            eqs = eqs.expand_device_blocks(y)
        from Solverz.code_printer.build import _build_module
        return _build_module(
            eqs,
            y,
            name=name,
            directory=directory,
            jit=jit,
            make_hvp=make_hvp,
            output_code=output_code,
            cse=cse,
            shared_intermediates=shared_intermediates,
        )

    def render_module(
        self,
        mdl,
        variables,
        name: str,
        *,
        lang: str = 'python',
        directory: str | None = None,
        jit: bool = True,
        make_hvp: bool = False,
        cse: bool = True,
        shared_intermediates: bool = True,
    ):
        if lang != 'python':
            raise NotImplementedError(f"{lang} module renderer not implemented!")
        if getattr(mdl, 'device_blocks', None):
            mdl = mdl.expand_device_blocks(variables[0] if variables else None)
        from Solverz.code_printer.python import py_module_renderer
        py_module_renderer(
            mdl,
            *variables,
            name=name,
            directory=directory,
            numba=jit,
            make_hvp=make_hvp,
            cse=cse,
            shared_intermediates=shared_intermediates,
        )


_MODULE_BACKEND = _ModuleBuildBackend()
_INLINE_BACKEND = _InlineBuildBackend()

_BACKENDS: dict[str, Any] = {
    'module': _MODULE_BACKEND,
    'inline': _INLINE_BACKEND,
}

_DISCOVERED = False
_DISCOVERING = False

_BACKEND = contextvars.ContextVar(
    'solverz_build_backend',
    default=os.environ.get('SOLVERZ_BACKEND', 'inline').strip().lower(),
)


def _normalize_name(name: Any) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"build backend name must be a non-empty string, got {name!r}")
    return name.strip().lower()


def _is_backend_available(be: Any) -> bool:
    fn = getattr(be, 'is_available', None)
    return True if fn is None else bool(fn())


def _validate_backend(backend_obj: Any) -> None:
    if not hasattr(backend_obj, 'build') or not callable(backend_obj.build):
        raise TypeError("build backend missing required callable attribute 'build'")
    is_avail = getattr(backend_obj, 'is_available', None)
    if is_avail is not None and not callable(is_avail):
        raise TypeError("build backend 'is_available' must be callable when defined")
    render_fn = getattr(backend_obj, 'render_module', None)
    if render_fn is not None and not callable(render_fn):
        raise TypeError("build backend 'render_module' must be callable when defined")


def register_build_backend(
    name_or_backend: str | BuildBackend,
    backend_obj: BuildBackend | None = None,
    *,
    overwrite: bool = False,
) -> BuildBackend:
    """Register a build backend under a case-insensitive canonical name.

    Supports both ``register_build_backend(name, backend_obj, overwrite=...)``
    and ``register_build_backend(backend_obj, overwrite=...)`` (reading
    ``backend_obj.name``).
    """
    if backend_obj is None:
        backend_obj = name_or_backend
        if not hasattr(backend_obj, 'name'):
            raise TypeError("build backend missing required attribute 'name'")
        raw_name = backend_obj.name
    else:
        raw_name = name_or_backend

    key = _normalize_name(raw_name)
    _validate_backend(backend_obj)
    if not overwrite and key in _BACKENDS:
        raise ValueError(
            f"build backend {key!r} is already registered (pass overwrite=True to replace)"
        )
    _BACKENDS[key] = backend_obj
    return backend_obj


def unregister_build_backend(name: str) -> BuildBackend:
    """Remove a registered external build backend by name and return it.

    Built-in backends ``'inline'`` and ``'module'`` cannot be unregistered.
    """
    key = str(name).strip().lower()
    if key in _BUILTIN_BACKENDS:
        raise ValueError(f"cannot unregister built-in build backend {key!r}")
    if key not in _BACKENDS:
        raise KeyError(f"build backend {name!r} is not registered")
    return _BACKENDS.pop(key)


def _register_entry_point_result(ep_name: str, obj: Any) -> None:
    if obj is None:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = _normalize_name(k)
            if key not in _BACKENDS:
                register_build_backend(key, v, overwrite=False)
        return
    if hasattr(obj, 'build') and callable(obj.build):
        raw_name = getattr(obj, 'name', None) or ep_name
        key = _normalize_name(raw_name)
        if key not in _BACKENDS:
            register_build_backend(key, obj, overwrite=False)
        ep_key = _normalize_name(ep_name)
        if ep_key != key and ep_key not in _BACKENDS:
            register_build_backend(ep_key, obj, overwrite=False)
        return
    raise TypeError(
        f"entry point {ep_name!r} returned unsupported build backend object {type(obj).__name__!r}"
    )


def ensure_build_backends_discovered() -> None:
    """Lazily discover and register ``solverz.build_backend`` entry points once.

    Guarded against re-entrancy so plugins that call :func:`register_build_backend`
    or inspect this module while loading cannot trigger recursive discovery.
    """
    global _DISCOVERED, _DISCOVERING
    if _DISCOVERED or _DISCOVERING:
        return
    _DISCOVERING = True
    try:
        eps = importlib.metadata.entry_points(group=_ENTRY_POINT_GROUP)
        for ep in eps:
            try:
                loaded = ep.load()
                if isinstance(loaded, type) or (
                    callable(loaded) and not (hasattr(loaded, 'build') and callable(loaded.build))
                ):
                    result = loaded()
                else:
                    result = loaded
                _register_entry_point_result(ep.name, result)
            except Exception as exc:
                warnings.warn(f"Failed to load build_backend plugin {ep.name!r}: {exc}")
    finally:
        _DISCOVERING = False
        _DISCOVERED = True


def _reset_build_backend_discovery() -> None:
    """Reset the one-time discovery flag (for test isolation)."""
    global _DISCOVERED
    _DISCOVERED = False


def _check_name(name: Any) -> str:
    if type(name) is str and name in _BACKENDS:
        return name
    key = str(name).strip().lower()
    if key in _BACKENDS:
        return key
    ensure_build_backends_discovered()
    if key not in _BACKENDS:
        raise ValueError(f"backend must be one of {tuple(_BACKENDS)}, got {name!r}")
    return key


def get_build_backend(name: str) -> BuildBackend:
    """Return the registered :class:`BuildBackend` for ``name``."""
    key = _check_name(name)
    return _BACKENDS[key]


def available_backends(*, include_unavailable: bool = False) -> tuple[str, ...]:
    """Return canonical names of registered build backends."""
    ensure_build_backends_discovered()
    if include_unavailable:
        return tuple(_BACKENDS.keys())
    return tuple(name for name, be in _BACKENDS.items() if _is_backend_available(be))


def set_backend(name: str) -> None:
    """Set the default build backend for the rest of the script."""
    _BACKEND.set(_check_name(name))


def get_backend() -> str:
    """Return the currently selected build backend name."""
    return _BACKEND.get()


class backend:
    """Context manager scoping the build backend for a block::

        with backend('inline'):
            dae = made_numerical(sdae, y0)
    """

    def __init__(self, name: str):
        self.name = _check_name(name)
        self._token = None

    def __enter__(self):
        self._token = _BACKEND.set(self.name)
        return self

    def __exit__(self, *exc):
        _BACKEND.reset(self._token)
        return False


def resolve_backend(name: str | None = None) -> str:
    """An explicit backend name, or the global selection when ``None``."""
    target = name if name is not None else _BACKEND.get()
    return _check_name(target)


_OFF = ('0', 'false', 'no', 'off')


def resolve_cse(flag=None):
    """Whether the printed kernels compute each repeated subexpression once.

    An explicit ``flag`` wins. ``None`` reads ``SOLVERZ_CSE``, which is on
    unless it is ``0``, ``false``, ``no`` or ``off``.
    """
    if flag is not None:
        return bool(flag)
    return os.environ.get('SOLVERZ_CSE', '1').strip().lower() not in _OFF
