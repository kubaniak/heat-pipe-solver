import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "2d"))
import numpy as np
from setup_orig import *
fe = np.asarray(faces_evaporator)
vcf = np.asarray(vc_evap_cond_faces)
print("before: k(vc) max =", np.asarray(k.value)[vcf].max(), " Gamma(vc) max =", np.asarray(Gamma.value)[vcf].max())
T.setValue(800.)
print("after T=800K: k(vc) max = %.4g" % np.asarray(k.value)[vcf].max(), " Gamma(vc) max = %.4g" % np.asarray(Gamma.value)[vcf].max())
wf = np.asarray(wall_faces)
print("after T=800K: k(wall) mean = %.3f" % np.asarray(k.value)[wf].mean(), " Gamma(wall) mean = %.3f" % np.asarray(Gamma.value)[wf].mean())
print("b (Robin denominator) wall mean = %.3f" % np.asarray(b.value)[wf].mean())
