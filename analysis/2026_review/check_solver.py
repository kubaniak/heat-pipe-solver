import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "2d"))
import numpy as np
from setup_orig import *
import fipy
from fipy.solvers import DefaultSolver
s = DefaultSolver()
print("FiPy", fipy.__version__, "solver suite:", fipy.solvers.solver_suite if hasattr(fipy.solvers,'solver_suite') else '?', "| DefaultSolver:", type(s).__name__, "tol:", s.tolerance, "criterion:", getattr(s,'criterion',None), "iterations:", s.iterations)
V = np.asarray(mesh.cellVolumes)*2*np.pi
rhocp = cp*rho
first_zero = None
for step in range(1, 400):
    rc0 = np.asarray(rhocp.value).copy(); T0 = np.asarray(T.value).copy()
    P = np.sum(np.asarray(evap_source.value)*V)
    res = eq.sweep(var=T, dt=0.1)
    S = np.sum(rc0*(np.asarray(T.value)-T0)*V)/0.1
    if abs(S) < 0.5*P and first_zero is None:
        first_zero = step
        print(f"first stalled step: {step}, P={P:.3f} W, dE/dt={S:.3g} W, residual returned={res:.3g}")
print("max T after 400 steps (40 s):", np.asarray(T.value).max())
