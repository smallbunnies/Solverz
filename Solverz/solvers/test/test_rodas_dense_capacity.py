"""A requested dense grid can exceed the default accepted-step buffer."""
import numpy as np
from Solverz import Model,Var,Ode,Opt,Rodas,made_numerical


def test_dense_grid_exceeding_initial_buffer(tmp_path):
    m=Model();m.x=Var('x',[0.]);m.rate=Ode('rate',1.,m.x)
    e,y=m.create_instance();n=made_numerical(e,y,backend='module',jit=True,directory=str(tmp_path))
    grid=np.linspace(0.,.02,20003)
    s=Rodas(n,grid,y.array,Opt(rtol=1e-7,atol=1e-9,hinit=.01,hmax=.01,pbar=False))
    np.testing.assert_array_equal(s.T,grid)
    np.testing.assert_allclose(s.Y[:,0],grid,rtol=0,atol=1e-13)
