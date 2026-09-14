"""Infinite endpoints in an external loop function survive JIT printing."""
import numpy as np
import sympy as sp
from Solverz import Idx,LoopEqn,Model,Var,made_numerical


class UnboundedIdentity(sp.Function):
    """Identity written as an unbounded clamp to exercise both endpoints."""
    def fdiff(self,argindex=1):
        return sp.Integer(1 if argindex==1 else 0)
    def _numpycode(self,printer,**kwargs):
        x,lo,hi=[printer._print(a) for a in self.args]
        return f'np.minimum(np.maximum({x}, {lo}), {hi})'


def test_loop_infinite_function_arguments(tmp_path):
    m=Model();m.x=Var('x',[-2.,.5,3.]);i=Idx('i',3)
    m.row=LoopEqn('row',outer_index=i,body=UnboundedIdentity(m.x[i],-sp.oo,sp.oo)**2,model=m)
    e,y=m.create_instance();n=made_numerical(e,y,backend='module',jit=True,directory=str(tmp_path))
    np.testing.assert_array_equal(n.F(y.array,n.p),[4.,.25,9.])
    np.testing.assert_array_equal(n.J(y.array,n.p).diagonal(),[-4.,1.,6.])
