import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "2d"))
import numpy as np
from setup_orig import *
rf = np.asarray(r_face); 
print("unique radial face positions (r):", np.unique(np.round(rf, 12)))
print("R_vc=%r R_wick=%r R_wall=%r" % (dimensions['R_vc'], dimensions['R_wick'], dimensions['R_wall']))
masks = dict(vc=np.asarray(vc_faces), wick=np.asarray(wick_faces), wall=np.asarray(wall_faces))
for R in np.unique(rf):
    sel = rf == R
    owners = [name for name, m in masks.items() if m[sel].all()]
    print(f"r={R!r:24} n={sel.sum():4d} assigned to: {owners or 'NONE -> k = 0'}")
none = ~(masks['vc'] | masks['wick'] | masks['wall'])
print("faces with no material (k=0):", none.sum(), "at r =", np.unique(rf[none]))
print("k on those faces at 800 K:", end=" "); T.setValue(800.); print(np.unique(np.asarray(k.value)[none]))
# cell masks: any cell unassigned?
rc = np.asarray(r_cell)
cm = np.asarray(vc_cells) | np.asarray(wick_cells) | np.asarray(wall_cells)
print("cells with no material:", (~cm).sum())
