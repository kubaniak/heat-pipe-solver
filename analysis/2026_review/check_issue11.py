import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "2d"))
import numpy as np
from setup_orig import *
twopi = 2*np.pi
V = np.asarray(mesh.cellVolumes); A = np.asarray(mesh._faceAreas)
fe = np.asarray(faces_evaporator)
print(f"FiPy face area check: sum(r*dz) = {np.sum(np.asarray(r_face)[fe]*0.982/500):.7f} vs _faceAreas {A[fe].sum():.7f}")
print(f"heated area x2pi = {A[fe].sum()*twopi:.7f} m^2 ; q*A = {q*A[fe].sum()*twopi:.3f} W")
print(f"implemented source x2pi = {np.sum(np.asarray(evap_source.value)*V)*twopi:.5f} W")
# corrected equation, same everything else
fixed = (TransientTerm(coeff=cp*rho, var=T) == DiffusionTerm(coeff=Gamma, var=T) + (RobinCoeff * g).divergence
      - ImplicitSourceTerm(coeff=(RobinCoeff * a.dot(n)).divergence, var=T)
      + (faces_evaporator * q).divergence)
rc0 = np.asarray((cp*rho).value).copy(); T0 = np.asarray(T.value).copy()
fixed.sweep(var=T, dt=0.1)
dE = np.sum(rc0*(np.asarray(T.value)-T0)*V)*twopi
print(f"corrected first step: stored heat rate = {dE/0.1:.3f} W, max dT = {np.max(np.asarray(T.value)-T0):.4f} K")
# sign check: vector form with inward flux
T.setValue(T_amb)
alt = (faces_evaporator * q * n).divergence
print(f"vector form (q*n) integral x2pi = {np.sum(np.asarray(alt.value)*V)*twopi:.3f} W")
