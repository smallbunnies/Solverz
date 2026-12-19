import inspect
from typing import List

from Solverz.code_printer.backend import (
    _BUILTIN_BACKENDS,
    get_build_backend,
    resolve_backend,
    resolve_cse,
)
from Solverz.code_printer.python import py_module_renderer
from Solverz.equation.equations import AE, FDAE, DAE
from Solverz.variable.variables import Vars


def _accepts_kwarg(fn, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg_name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


class module_printer:
    def __init__(self,
                 mdl: AE | FDAE | DAE,
                 variables: Vars | List[Vars],
                 name: str,
                 lang='python',
                 make_hvp=False,
                 directory=None,
                 jit=True,
                 cse=None,
                 shared_intermediates=True,
                 backend=None,
                 output_code=False):
        self.name = name
        self.lang = lang
        self.mdl = mdl
        if isinstance(variables, Vars):
            self.variables = [variables]
        else:
            self.variables = variables
        self.make_hvp = make_hvp
        self.directory = directory
        self.jit = jit
        #: whether each kernel computes its repeated subexpressions once;
        #: ``None`` takes ``SOLVERZ_CSE``, on by default
        self.cse = resolve_cse(cse)
        #: whether each Intermediate is computed once per call in a node
        #: function, or printed in every kernel that reads it
        self.shared_intermediates = shared_intermediates
        #: resolved build backend name (default follows ``resolve_backend``)
        self.backend = resolve_backend(backend)
        #: whether backends that support source export retain readable code
        self.output_code = bool(output_code)

    def render(self):
        if self.backend not in _BUILTIN_BACKENDS:
            be = get_build_backend(self.backend)
            is_avail = getattr(be, 'is_available', None)
            if is_avail is not None and not is_avail() and not getattr(be, 'supports_fallback', False):
                raise RuntimeError(f"build backend {self.backend!r} is registered but not available")
            render_fn = getattr(be, 'render_module', None)
            if callable(render_fn):
                kwargs = dict(
                    directory=self.directory,
                    jit=self.jit,
                    make_hvp=self.make_hvp,
                    cse=self.cse,
                    shared_intermediates=self.shared_intermediates,
                )
                if _accepts_kwarg(render_fn, 'output_code'):
                    kwargs['output_code'] = self.output_code
                if _accepts_kwarg(render_fn, 'lang'):
                    kwargs['lang'] = self.lang
                elif self.lang != 'python':
                    raise NotImplementedError(f"{self.lang} module renderer not implemented!")
                return render_fn(self.mdl, self.variables, self.name, **kwargs)
        if self.lang == 'python':
            py_module_renderer(self.mdl,
                               *self.variables,
                               name=self.name,
                               directory=self.directory,
                               numba=self.jit,
                               make_hvp=self.make_hvp,
                               cse=self.cse,
                               shared_intermediates=self.shared_intermediates)
        else:
            raise NotImplementedError(f"{self.lang} module renderer not implemented!")
