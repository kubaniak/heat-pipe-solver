"""Parameterised re-run of src/2d/main.py.

With no flags this reproduces the shipped main.py equation exactly.
Each flag switches on one fix so their effects can be separated.

  --fix-source   issue #11: inject q, not q/k, at the heater faces
  --live-k       make the diffusion coefficient track T (Gamma was a frozen copy of k at 290 K)
  --radiation    add eps*sigma*(T^4 - T_amb^4) loss on the condenser (config has eps=0.645, unused)
  --fix-wick-cp  wick heat capacity = sum(eps_i rho_i cp_i) instead of rho_mix * cp_mix
  --hfg2         vapor k_eff with h_fg^2 instead of h_l*h_fg (evap/cond) / h_v*h_fg (adiabatic)
  --sonic        cap axial vapor heat flux at the local sonic limit
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "2d"))

import argparse, sys, time
import numpy as np
from fipy import LinearLUSolver, CellVariable, TransientTerm, DiffusionTerm, FaceVariable, ImplicitSourceTerm
from fipy.tools import numerix as npx
from params import get_all_params, get_param_group
import material_properties as mp
from mesh import generate_composite_mesh

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--t-end", type=float, default=3000.)
ap.add_argument("--dt", type=float, default=0.1)
ap.add_argument("--default-solver", action="store_true", help="use FiPy default solver (stalls with scipy LU)")
for f in ["fix-source", "live-k", "radiation", "fix-wick-cp", "hfg2", "sonic"]:
    ap.add_argument("--" + f, action="store_true")
args = ap.parse_args()

all_params = get_all_params()
mesh_params = get_param_group('mesh'); dimensions = get_param_group('dimensions')
parameters = get_param_group('parameters'); constants = get_param_group('constants')
Na = mp.get_sodium_properties(); steel = mp.get_steel_properties()
L_total = all_params['L_e'] + all_params['L_a'] + all_params['L_c']

mesh, _ = generate_composite_mesh(mesh_params, dimensions)
r_face, z_face = mesh.faceCenters
r_cell, z_cell = mesh.cellCenters
T = CellVariable(name="Temperature", mesh=mesh, value=all_params["T_amb"], hasOld=False)
T_amb = parameters['T_amb']; h = 5.0
D = dimensions

vc_cells = (r_cell < D['R_vc'])
vc_evap_cond_cells = vc_cells & ((z_cell < D['L_e']) | (z_cell > (D['L_e'] + D['L_a'])))
vc_adiabatic_cells = vc_cells & ((z_cell > D['L_e']) & (z_cell < D['L_e'] + D['L_a']))
wick_cells = ((D['R_vc'] < r_cell) & (r_cell < D['R_wick']))
wall_cells = (r_cell > D['R_wick'])
wall_evap_adia_cells = wall_cells & (z_cell < D['L_e'] + D['L_a'])
wall_cond_cells = wall_cells & (z_cell > (D['L_e'] + D['L_a']))
vc_faces = (r_face <= D['R_vc'])
vc_evap_cond_faces = vc_faces & ((z_face < D['L_e']) | (z_face > (D['L_e'] + D['L_a'])))
vc_adiabatic_faces = vc_faces & ((z_face > D['L_e']) & (z_face < D['L_e'] + D['L_a']))
wick_faces = ((D['R_vc'] < r_face) & (r_face < D['R_wick']))
wall_faces = (r_face > D['R_wick'])

Tf = T.faceValue
M, Rg, Rv = parameters['M_g_sodium'], constants['R'], D['R_vc']

def k_vc(region):
    if not args.hfg2:
        return mp.k_eff_vc(Tf, mesh, region, Na, D, parameters, constants)
    P, mu, hfg = Na['vapor_pressure'](Tf), Na['viscosity'](Tf), Na['heat_of_vaporization'](Tf)
    base = (Rv**2 * P) / (4 if region == 'evap_cond' else 8) / mu + (2*Rv/3) * npx.sqrt(8*Rg*Tf/(npx.pi*M))
    return base * hfg * hfg * M**2 * P / (Rg**2 * Tf**3)

k_vc_ec, k_vc_ad = k_vc('evap_cond'), k_vc('adiabatic')
if args.sonic:
    # local sonic limit (monatomic vapor, specific gas constant R/M), applied to axial vapor faces only
    gamma = 5. / 3.
    A_v = np.pi * Rv**2
    Q_s = (Na['density_vapor'](Tf) * A_v * Na['heat_of_vaporization'](Tf)
           * npx.sqrt(gamma * (Rg / M) * Tf) / npx.sqrt(2 * (gamma + 1)))
    axial = np.abs(np.asarray(mesh.faceNormals[1])) > 0.5
    k_cap = Q_s / (A_v * (abs(T.faceGrad[1]) + 1e-3))
    def cap(kk):
        return kk * (~axial) + axial * (kk * (kk <= k_cap) + k_cap * (kk > k_cap))
    k_vc_ec, k_vc_ad = cap(k_vc_ec), cap(k_vc_ad)

k = (k_vc_ec * vc_evap_cond_faces + k_vc_ad * vc_adiabatic_faces
     + mp.k_eff_wick(Tf, Na, steel, parameters) * wick_faces
     + steel['thermal_conductivity'](Tf) * wall_faces)

if args.fix_wick_cp:
    eps = parameters['porosity_wick']
    rNa = mp.get_rho_Na_i(T, parameters, Na['density_liquid'](T), Na['density_solid'](T))
    cNa = mp.get_c_p_Na_i(T, Na, parameters, Na['specific_heat_liquid'](T), Na['specific_heat_solid'](T))
    rhocp_wick = eps * rNa * cNa + (1 - eps) * steel['density_cond'](T) * steel['specific_heat'](T)
else:
    # original (shipped) formula: volume-weighted cp times volume-weighted rho
    eps = parameters['porosity_wick']
    cNa = mp.get_c_p_Na_i(T, Na, parameters, Na['specific_heat_liquid'](T), Na['specific_heat_solid'](T))
    cp_orig = eps * cNa + (1 - eps) * steel['specific_heat'](T)
    rhocp_wick = mp.rho_eff_wick(T, Na, steel, parameters) * cp_orig
rhocp = (Na['specific_heat_vapor_pressure'](T) * Na['density_vapor'](T)) * vc_cells \
    + rhocp_wick * wick_cells \
    + steel['specific_heat'](T) * (steel['density_evap_adia'](T) * wall_evap_adia_cells
                                   + steel['density_cond'](T) * wall_cond_cells)

faces_evaporator = (mesh.facesRight & ((z_face < D['L_input_right']) & (z_face > D['L_input_left'])))
faces_condenser = (mesh.facesRight & (z_face > (D['L_e'] + D['L_a'])) & (z_face < L_total))
q = parameters['Q_input_flux']

# --- Robin (convective) condenser BC, exactly as in main.py ---
if args.live_k:
    Gamma = k * (~faces_condenser)            # stays linked to T
else:
    Gamma = FaceVariable(mesh=mesh, value=k)  # main.py: frozen copy of k(290 K)
    Gamma.setValue(0., where=faces_condenser)
MA = npx.MA
tmp = MA.repeat(mesh._faceCenters[..., npx.NewAxis, :], 2, 1)
cellToFaceDistanceVectors = tmp - npx.take(mesh._cellCenters, mesh.faceCellIDs, axis=1)
tmp = npx.take(mesh._cellCenters, mesh.faceCellIDs, axis=1)
tmp = tmp[..., 1, :] - tmp[..., 0, :]
cellDistanceVectors = MA.filled(MA.where(MA.getmaskarray(tmp), cellToFaceDistanceVectors[:, 0], tmp))
dPf = FaceVariable(mesh=mesh, value=mesh._faceToCellDistanceRatio * cellDistanceVectors)
n = mesh.faceNormals
a = FaceVariable(mesh=mesh, value=h*n, rank=1)
b = k if args.live_k else FaceVariable(mesh=mesh, value=k, rank=0)
g = FaceVariable(mesh=mesh, value=h*T_amb, rank=0)
RobinCoeff = faces_condenser * k * n / (dPf.dot(a) + b)

evap = (faces_evaporator * q).divergence if args.fix_source else (faces_evaporator * (q/k)).divergence
eq = (TransientTerm(coeff=rhocp, var=T) == DiffusionTerm(coeff=Gamma, var=T) + (RobinCoeff * g).divergence
      - ImplicitSourceTerm(coeff=(RobinCoeff * a.dot(n)).divergence, var=T) + evap)

if args.radiation:
    eps_r, sigma = parameters['emissivity'], constants['sigma']
    h_rad = eps_r * sigma * (Tf**2 + T_amb**2) * (Tf + T_amb)   # linearised, lagged
    Hr = (faces_condenser * h_rad).divergence                     # h_rad * A / V on condenser cells
    eq = eq - ImplicitSourceTerm(coeff=Hr, var=T) + Hr * T_amb

# ---------------- time loop (as main.py: hasOld=False, one sweep per step) ----------------
V = np.asarray(mesh.cellVolumes) * 2 * np.pi
top_wall = np.asarray(wall_cells) & (np.asarray(r_cell) > D['R_wall'] - 2e-4)
zt = np.asarray(z_cell)[top_wall]; order = np.argsort(zt)
vc = np.asarray(vc_cells); zv = np.asarray(z_cell)[vc]; ov = np.argsort(zv)
fe = np.asarray(faces_evaporator)

save_times = sorted(set([1038., 1998., 2958.] + list(np.arange(300., args.t_end + 1, 300.)) + ([args.t_end] if args.t_end < 300 else [])))
save_times = [s for s in save_times if s <= args.t_end + 1e-9]
out = dict(z_wall=zt[order], z_vc=zv[ov], times=[], T_wall=[], T_vc=[], k_vc=[], E_in=[], E_stored=[])
E_in = E_st = 0.0
nsteps = int(round(args.t_end / args.dt)); si = 0
solver = None if args.default_solver else LinearLUSolver(tolerance=1e-15, iterations=3)
t0 = time.time()
for step in range(1, nsteps + 1):
    rc0 = np.asarray(rhocp.value).copy(); T0 = np.asarray(T.value).copy()
    P_in = np.sum(np.asarray(evap.value) * V)
    eq.sweep(var=T, dt=args.dt, solver=solver)
    E_in += P_in * args.dt
    E_st += np.sum(rc0 * (np.asarray(T.value) - T0) * V)
    t = step * args.dt
    if si < len(save_times) and t >= save_times[si] - 1e-9:
        Tw = np.asarray(T.value)[top_wall][order]
        kc = np.asarray(k.value)[np.asarray(vc_evap_cond_faces) | np.asarray(vc_adiabatic_faces)]
        out['times'].append(t); out['T_wall'].append(Tw); out['T_vc'].append(np.asarray(T.value)[vc][ov])
        out['k_vc'].append(kc.max()); out['E_in'].append(E_in); out['E_stored'].append(E_st)
        print(f"[{args.name}] t={t:7.1f}s  T_wall[min,max]=[{Tw.min():6.1f},{Tw.max():6.1f}] K  "
              f"P_in={P_in:7.2f} W  E_in={E_in/1e3:8.2f} kJ  E_stored={E_st/1e3:8.2f} kJ  "
              f"max k_vc={kc.max():.3g}  wall={time.time()-t0:6.0f}s", flush=True)
        si += 1
np.savez(os.path.join(HERE, "results", f"res_{args.name}.npz"),
         **{kk: np.array(vv) for kk, vv in out.items()}, flags=str(vars(args)))
print(f"[{args.name}] done in {time.time()-t0:.0f}s", flush=True)
