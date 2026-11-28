from numbers import Integral
from typing import Dict, Union
from sympy import Integer, Expr

from Solverz.sym_algebra.symbols import iVar, IdxVar, Para
from Solverz.equation.jac import Jac, JacBlock, KernelBlockSpec
from Solverz.utilities.address import Address
from Solverz.utilities.type_checker import is_zero

SolVar = Union[iVar, IdxVar]


class Hvp:

    def __init__(self, jac: Jac, PARAM=None) -> None:
        self.jac0 = jac
        self.jac1 = Jac()

        # first multiply jac by vector v
        self.eqn_column: Dict[str, Expr] = dict()
        v = Para("v_", internal_use=True)
        for eqn_name, jbs_row in self.jac0.blocks.items():
            expr = Integer(0)
            for var, jb in jbs_row.items():
                den_var_addr = parse_den_var_addr(jb.DenVarAddr)
                match jb.DiffVarType:
                    case "scalar":
                        match jb.DeriType:
                            case "scalar":
                                expr += jb.DeriExpr * v[den_var_addr]
                            case "vector":
                                expr += jb.DeriExpr * v[den_var_addr]
                            case _:
                                raise TypeError(
                                    f"Unknown Derivative type {jb.DiffVarType}!"
                                )
                    case "vector":
                        match jb.DeriType:
                            case "scalar":
                                expr += jb.DeriExpr * v[den_var_addr]
                            case "vector":
                                expr += jb.DeriExpr * v[den_var_addr]
                            case "matrix":
                                if isinstance(getattr(jb, 'block_spec', None), KernelBlockSpec):
                                    # a kernel block is opaque, see ``kernel_eqn.py``
                                    raise NotImplementedError(
                                        f"the Hessian-vector product (Hvp) is not available for "
                                        f"the kernel block d({eqn_name})/d({var.name}), which "
                                        f"is evaluated by the kernel "
                                        f"{jb.block_spec.kernel_block.kernel_name!r}")
                                raise NotImplementedError(
                                    "Matrix derivative not implemented in Hvp!"
                                )
                            case _:
                                raise TypeError(
                                    f"Unknown Derivative type {jb.DiffVarType}!"
                                )
                    case _:
                        raise TypeError(f"Unknown DiffVarType {jb.DiffVarType}!")
            self.eqn_column[eqn_name] = expr

        # derive Jac
        for eqn_name, jbs_row in self.jac0.blocks.items():
            for var, jb in jbs_row.items():
                DeriExpr = self.eqn_column[eqn_name].diff(jb.DiffVar)
                if not is_zero(DeriExpr):
                    self.jac1.add_block(
                        eqn_name,
                        var,
                        JacBlock(
                            eqn_name,
                            jb.EqnAddr,
                            jb.DiffVar,
                            jb.DiffVarValue,
                            jb.VarAddr,
                            DeriExpr,
                            jb.Value0,
                            PARAM=PARAM,
                        ),
                    )

    def __setstate__(self, state):
        """Drop legacy snapshotted ``blocks_sorted`` attribute if unpickling older objects."""
        state = dict(state)
        state.pop('blocks_sorted', None)
        self.__dict__.update(state)

    @property
    def blocks_sorted(self) -> Dict[str, Dict[SolVar, JacBlock]]:
        return self.jac1.blocks_sorted


def parse_den_var_addr(den_var_addr: slice | int):
    if isinstance(den_var_addr, Integral):
        idx = int(den_var_addr)
        den_var_addr = slice(idx, idx + 1)
    if den_var_addr.stop - den_var_addr.start == 1:
        return den_var_addr.start
    else:
        return den_var_addr
