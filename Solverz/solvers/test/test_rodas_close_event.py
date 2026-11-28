"""A real event near an accepted step is not a duplicate event."""
import numpy as np
import pytest
from Solverz import Model,Var,Ode,Opt,Rodas,made_numerical


@pytest.mark.parametrize("offset",[0.,1e-9])
def test_event_close_to_accepted_step_is_located(tmp_path,offset):
    m=Model();m.x=Var('x',[0.]);m.rate=Ode('rate',1.,m.x)
    e,y=m.create_instance();n=made_numerical(e,y,backend='module',jit=True,directory=str(tmp_path))
    event_time=.005+offset
    def event(t,y):return np.array([t-event_time]),np.array([1]),np.array([1])
    s=Rodas(n,[0.,.02],y.array,Opt(rtol=1e-7,atol=1e-9,hinit=.005,hmax=.005,pbar=False,event=event,event_duration=1e-8))
    assert abs(s.T[-1]-event_time)<1e-12
    assert np.asarray(s.ie).reshape(-1).tolist()==[0]
