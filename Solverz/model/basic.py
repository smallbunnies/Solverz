from typing import Dict
import warnings

import numpy as np
from Solverz.equation.equations import AE, FDAE, DAE
from Solverz.equation.param import ParamBase, Param
from Solverz.equation.eqn import Eqn, Ode, LoopEqn
from Solverz.equation.kernel_eqn import KernelEqn
from Solverz.equation.device_block import DeviceBlock
from Solverz.utilities.address import Address
from Solverz.variable.variables import Vars
from Solverz.variable.ssymbol import Var, AliasVar
from Solverz.sym_algebra.intermediate import Intermediate, AUTO_PREFIX, all_intermediates, extract_intermediates
from Solverz.num_api.Array import Array
from Solverz.utilities.miscellaneous import rearrange_list


class Model:

    _INTERNAL_DICTS = ('eqn_dict', 'var_dict', 'param_dict', 'alias_dict', 'inter_dict', 'device_block_dict')

    def __new__(cls, *args, fast_dag: bool = False, **kwargs):
        if fast_dag:
            try:
                from Solarz.dag import FastDagModel
            except ImportError as exc:
                raise ImportError(
                    "Model(fast_dag=True) requires Solarz with the native 'dag' stream installed"
                ) from exc
            return FastDagModel(*args, **kwargs)
        return super().__new__(cls)

    def __init__(self, *, fast_dag: bool = False):
        _ = fast_dag
        self.eqn_dict = dict()
        self.var_dict: Dict[str, Var] = dict()
        self.param_dict = dict()
        self.alias_dict = dict()
        self.inter_dict: Dict[str, Intermediate] = dict()
        self.device_block_dict: Dict[str, DeviceBlock] = dict()

    def __setstate__(self, state):
        """Restore pickled ``Model`` instances saved before ``inter_dict`` or ``device_block_dict``."""
        self.__dict__.update(state)
        if 'inter_dict' not in self.__dict__:
            self.inter_dict = {}
        if 'device_block_dict' not in self.__dict__:
            self.device_block_dict = {}

    def init_var(self, name):
        init_func = Eqn(f'init_func_{name}', self.var_dict[name].init)
        args = []
        for arg in init_func.SYMBOLS.keys():
            if arg in self.param_dict:
                args += [self.param_dict[arg].value]
            elif arg in self.var_dict:
                if self.var_dict[arg].value is not None:
                    args += [self.var_dict[arg].value]
                else:
                    args += [self.init_var(arg)]
        self.var_dict[name].value = Array(init_func.NUM_EQN(*args), dim=1)

    def extract_intermediates(self, prefix: str = AUTO_PREFIX):
        """Name each subtree that the model's equations repeat, in one
        equation or across several, as an ``Intermediate`` ``<prefix><n>``,
        and replace the equations by ones that read the nodes, see
        :func:`Solverz.sym_algebra.intermediate.extract_intermediates`.
        The nodes the model already holds stay; a ``LoopEqn``, a
        ``KernelEqn``, an equation holding ``Mat_Mul``, ``Diag``, an indexed
        node or a matrix parameter, and one holding a ``Piecewise`` or a
        relational, are left alone. Returns the new nodes. The equation attributes are replaced
        by new ``Eqn`` or ``Ode`` objects of the same name, with the
        provenance ``source`` copied, so a reference taken before the call
        is stale. A second call finds nothing to name and numbers from the
        last node of the prefix, so it changes nothing.
        """
        names = [k for k, v in vars(self).items()
                 if isinstance(v, Eqn) and not isinstance(v, (LoopEqn, KernelEqn))
                 and not v.mixed_matrix_vector]
        eqns = [getattr(self, k) for k in names]
        held = [n.name for n in all_intermediates([e.RHS for e in eqns]) if n.name.startswith(prefix)]
        start = 1 + max((int(n[len(prefix):]) for n in held if n[len(prefix):].isdigit()), default=-1)
        nodes, reduced = extract_intermediates([e.RHS for e in eqns], prefix=prefix, start=start)
        if not nodes:
            return []
        for key, eqn, rhs in zip(names, eqns, reduced):
            if rhs is eqn.RHS:
                continue
            new = Ode(eqn.name, rhs, eqn.diff_var) if isinstance(eqn, Ode) else Eqn(eqn.name, rhs)
            source = getattr(eqn, 'source', None)
            new.source = dict(source) if isinstance(source, dict) else source
            setattr(self, key, new)
        return nodes

    def create_instance(self, eqn_sequence=None, var_sequence=None, auto_intermediates=False):
        """The equations and the initial values of the model.

        With ``auto_intermediates`` the subtrees the equations repeat are
        named as intermediates first, see :meth:`extract_intermediates`,
        which replaces the model's equation attributes, so that the
        derivatives are taken on the expression graph and the printers
        compute each once; a string names the prefix of the nodes instead
        of ``_ai_``.
        """
        if auto_intermediates:
            self.extract_intermediates(auto_intermediates if isinstance(auto_intermediates, str) else AUTO_PREFIX)
        attr_dict = vars(self)

        eqn_type = 'AE'
        nstep = None
        ordered_items = []
        for key, value in attr_dict.items():
            if isinstance(value, (Ode, Eqn)):
                self.eqn_dict[key] = value
                ordered_items.append(value)
            elif isinstance(value, DeviceBlock):
                self.device_block_dict[key] = value
                ordered_items.append(value)
            elif isinstance(value, Var):
                self.var_dict[key] = value
            elif isinstance(value, ParamBase):
                self.param_dict[key] = value
                # Only **sparse** dim=2 parameters get decomposed into
                # their CSC components (``_data``, ``_indices``,
                # ``_indptr``, ``_shape0``) for legacy backends that
                # consume these flat arrays. Dense ``dim=2`` parameters
                # have no ``.indices`` / ``.indptr`` — attempting to
                # decompose them yields a ``memoryview`` (from
                # ``ndarray.data``) which then crashes deep in
                # ``Array``.
                if value.sparse and value.dim == 2:
                    self.param_dict[key + '_data'] = Param(key + '_data', value.v.data)
                    self.param_dict[key + '_indices'] = Param(key + '_indices', value.v.indices, dtype=int)
                    self.param_dict[key + '_indptr'] = Param(key + '_indptr', value.v.indptr, dtype=int)
                    self.param_dict[key + '_shape0'] = Param(key + '_shape0', value.v.shape[0], dtype=int)
            elif isinstance(value, AliasVar):
                nstep = 1 if nstep is None else nstep
                self.alias_dict[key] = value
                nstep = np.max([nstep, value.step])
            elif isinstance(value, Intermediate):
                self.inter_dict[key] = value
            else:
                # IndexSet attributes carry an auxiliary 1-D int Param
                # that the generated kernel needs whenever the body
                # rewriter emitted a gather through this set. Register
                # the Param only when the set actually materialised
                # one (i.e. a body ended up using ``set_param[i]``);
                # set._param stays None when no gather was needed.
                from Solverz.equation.eqn import IndexSet
                if isinstance(value, IndexSet) and value._param is not None:
                    self.param_dict[key] = value._param

        has_odes = any(isinstance(arg, Ode) for arg in self.eqn_dict.values()) or any(
            db.has_odes for db in self.device_block_dict.values()
        )
        if has_odes:
            if nstep is not None:
                raise ValueError("DAE object cannot have iAliasVar!")
            eqn_type = 'DAE'
        elif nstep is not None:
            eqn_type = 'FDAE'

        if eqn_type == 'AE':
            eqs = AE(ordered_items)
        elif eqn_type == 'DAE':
            eqs = DAE(ordered_items)
        elif eqn_type == 'FDAE':
            eqs = FDAE(ordered_items, nstep=nstep)
        else:
            raise TypeError(f"Equation type {eqn_type} not implemented!")

        for name, param in self.param_dict.items():
            if isinstance(param, ParamBase):
                eqs.param_initializer(name, param)

        # an intermediate is a local variable of the generated kernels, so
        # its name can be that of no variable, parameter or alias, also one
        # that no equation reads
        taken = set()
        for d in (self.var_dict, self.param_dict, self.alias_dict):
            taken.update(d)
            taken.update(getattr(v, 'name', k) for k, v in d.items())
        taken.update(eqs.PARAM)
        named = {n.name for n in eqs.intermediates} | {n.name for n in self.inter_dict.values()}
        clash = sorted(named & taken)
        if clash:
            raise ValueError(f"Intermediate name(s) {clash} are also names of variables, "
                             f"parameters or aliases of the model")

        a = Address()
        # initialize variables and assign the addresses
        var_list = list(self.var_dict.keys())
        if var_sequence is None:
            var_sequence = var_list
        else:
            var_sequence = rearrange_list(var_list, var_sequence)

        for name in var_sequence:
            var = self.var_dict[name]
            if var.value is None and var.init is None:
                raise ValueError(f'Variable {name} not initialized and init func not provided!')
            elif var.value is None and var.init is not None:
                self.init_var(name)
            a.add(name, self.var_dict[name].value.shape[0])

        array = np.zeros((a.total_size,))
        for var in a.object_list:
            array[a.slice(var)] = self.var_dict[var].value
        y0 = Vars(a, array)
        if eqn_type == 'FDAE':
            for i in range(nstep):
                eqs.update_param(y0.derive_alias(f'_tag_{i}'))
        # eqs.FormJac(y0)
        if eqn_sequence is not None:
            eqn_sequence = rearrange_list(list(eqs.a.object_list), eqn_sequence)
            eqs.a.reorder(eqn_sequence)
        eqs.assign_eqn_var_address(y0)

        if eqs.eqn_size != eqs.vsize:
            warnings.warn(f'Equation size {eqs.eqn_size} and variable size {eqs.vsize} not equal!')

        return eqs, y0

    def rename(self, suffix: str, *, sep: str = '_') -> 'Model':
        """Suffix every model-element attribute of ``self`` with ``f'{sep}{suffix}'``.

        Renames ``Var``, ``ParamBase`` (including ``Param``, ``IdxParam``,
        ``TimeSeriesParam``), ``AliasVar``, ``Eqn`` (including ``Ode``,
        ``LoopEqn``, ``LoopOde``, ``KernelEqn``, ``KernelOde``),
        ``Intermediate``, and ``IndexSet`` attributes in place, leaving
        internal dicts and ``_``-prefixed private attributes untouched, and
        returns ``self``.

        Note that symbolic element ``.name`` attributes and cached SymPy
        symbols are not mutated (callers construct suffixed symbols ahead of
        time). Already-populated internal element dictionaries are re-keyed to
        stay consistent.
        """
        if not isinstance(suffix, str) or not suffix:
            raise ValueError(f"Model.rename() requires a non-empty string suffix, got {suffix!r}")

        from Solverz.equation.eqn import IndexSet
        element_types = (Var, ParamBase, AliasVar, Eqn, Intermediate, IndexSet, DeviceBlock)
        skip = set(self._INTERNAL_DICTS)

        old_keys = [
            k for k, v in self.__dict__.items()
            if k not in skip and not k.startswith('_') and isinstance(v, element_types)
        ]
        if not old_keys:
            return self

        renamed = {f"{k}{sep}{suffix}": self.__dict__[k] for k in old_keys}
        remaining = set(self.__dict__) - set(old_keys)
        collisions = sorted(set(renamed) & remaining)
        if collisions:
            raise ValueError(
                f"Model.rename({suffix!r}) collides with existing attribute(s): {collisions}"
            )

        for k in old_keys:
            del self.__dict__[k]
        self.__dict__.update(renamed)

        for dname in self._INTERNAL_DICTS:
            d = getattr(self, dname, None)
            if isinstance(d, dict) and d:
                setattr(self, dname, {f"{k}{sep}{suffix}": v for k, v in d.items()})

        return self

    def merge(self, other: 'Model', *, overwrite: bool = False) -> 'Model':
        """Merge public attributes and intermediates of ``other`` into ``self``.

        Skips the internal dictionaries (``eqn_dict``, ``var_dict``,
        ``param_dict``, ``alias_dict``, ``inter_dict``) and ``_``-prefixed
        private attributes on ``other`` so private stamps and internal tables
        are never clobbered. Any already-populated entries in
        ``other.inter_dict`` are merged into ``self.inter_dict``.

        When ``overwrite`` is False (default), differing values for the same
        attribute name raise ``ValueError`` while shared/equal objects are
        accepted. Returns ``self``.
        """
        if not isinstance(other, Model):
            raise TypeError(f"Model.merge() expects a Model, got {type(other).__name__}")

        skip = set(self._INTERNAL_DICTS)
        incoming = {
            k: v for k, v in other.__dict__.items()
            if k not in skip and not k.startswith('_')
        }
        if overwrite:
            self.__dict__.update(incoming)
        else:
            self._merge_with_collision_check(incoming)

        if other.inter_dict:
            if not overwrite:
                inter_collisions = [
                    k for k, v in other.inter_dict.items()
                    if k in self.inter_dict and not _values_considered_equal(self.inter_dict[k], v)
                ]
                if inter_collisions:
                    raise ValueError(
                        f"Model.merge() would overwrite intermediate(s) with differing definitions: "
                        f"{sorted(inter_collisions)}"
                    )
            self.inter_dict.update(other.inter_dict)

        return self

    def add(self, m):
        if isinstance(m, Model):
            self.merge(m)
        elif isinstance(m, (Var, ParamBase, Eqn, Ode, Intermediate, DeviceBlock)):
            self._merge_with_collision_check({m.name: m})
        elif isinstance(m, dict):
            self._merge_with_collision_check(m)
        else:
            raise ValueError(f"Unknown element type {type(m)}")

    def _merge_with_collision_check(self, incoming: dict):
        collisions = []
        for key, new_val in incoming.items():
            if key in self.__dict__:
                existing = self.__dict__[key]
                if not _values_considered_equal(existing, new_val):
                    collisions.append((key, existing, new_val))
        if collisions:
            lines = [
                f"  - {k!r}: existing={type(old).__name__} vs incoming={type(new).__name__}"
                for k, old, new in collisions
            ]
            raise ValueError(
                "Model.add() would overwrite the following attribute(s) with "
                "differing values — rename one side or share the same object:\n"
                + "\n".join(lines)
            )
        self.__dict__.update(incoming)


def _values_considered_equal(a, b) -> bool:
    """True when Model.add can safely skip the collision for key shared by two attribute dicts.

    Identity first (shared objects like a global ``Cp`` Param), then value-level
    equality for ParamBase / numpy arrays / plain containers. On any comparison
    failure, return False so the collision is reported.
    """
    if a is b:
        return True
    if isinstance(a, ParamBase) and isinstance(b, ParamBase):
        if a.name != b.name or a.dim != b.dim or getattr(a, 'sparse', False) != getattr(b, 'sparse', False):
            return False
        try:
            return bool(np.array_equal(np.asarray(a.v), np.asarray(b.v)))
        except Exception:
            return False
    try:
        eq = (a == b)
    except Exception:
        return False
    if isinstance(eq, np.ndarray):
        return bool(eq.all())
    try:
        return bool(eq)
    except Exception:
        return False
