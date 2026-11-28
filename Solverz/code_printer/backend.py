"""Which build of a numerical model ``made_numerical`` returns by default.

``'inline'``, the default, compiles the printed code in the running process;
``'module'`` renders a Python module with Numba kernels, cached on disk by the
structure of the model. The choice can be made for the rest of the script
(``set_backend``), for a block (the ``backend`` context manager), or per call
(``made_numerical(..., backend=...)``), and the default is read at import from
``SOLVERZ_BACKEND``. A ``ContextVar`` keeps the selection thread- and
async-safe, the way the linear solver selection is kept.
"""
import contextvars
import os

_BACKENDS = ('module', 'inline')

_BACKEND = contextvars.ContextVar(
    'solverz_build_backend',
    default=os.environ.get('SOLVERZ_BACKEND', 'inline').lower())


def _check_name(name):
    name = str(name).lower()
    if name not in _BACKENDS:
        raise ValueError(f"backend must be 'module' or 'inline', got {name!r}")
    return name


def set_backend(name):
    """Set the default build backend for the rest of the script."""
    _BACKEND.set(_check_name(name))


def get_backend():
    """Return the currently selected build backend, 'module' or 'inline'."""
    return _BACKEND.get()


class backend:
    """Context manager scoping the build backend for a block::

        with backend('inline'):
            dae = made_numerical(sdae, y0)
    """

    def __init__(self, name):
        self.name = _check_name(name)
        self._token = None

    def __enter__(self):
        self._token = _BACKEND.set(self.name)
        return self

    def __exit__(self, *exc):
        _BACKEND.reset(self._token)
        return False


def resolve_backend(name=None):
    """An explicit backend name, or the global selection when ``None``."""
    return _check_name(name) if name is not None else _BACKEND.get()


_OFF = ('0', 'false', 'no', 'off')


def resolve_cse(flag=None):
    """Whether the printed kernels compute each repeated subexpression once.

    An explicit ``flag`` wins. ``None`` reads ``SOLVERZ_CSE``, which is on
    unless it is ``0``, ``false``, ``no`` or ``off``.
    """
    if flag is not None:
        return bool(flag)
    return os.environ.get('SOLVERZ_CSE', '1').strip().lower() not in _OFF
