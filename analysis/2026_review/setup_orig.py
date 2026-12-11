"""Reproduces the equation setup of src/2d/main.py (lines 14-152) verbatim,
so it can be probed without running the time loop / plotting."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "2d"))

import sys
from fipy import CellVariable, TransientTerm, DiffusionTerm, FaceVariable, ImplicitSourceTerm
from fipy.tools import numerix as npx
from params import get_all_params, get_param_group
from material_properties import get_wick_properties, get_vc_properties, get_steel_properties, get_sodium_properties
from mesh import generate_composite_mesh
from material_properties import get_c_p_Na_i, c_p_sodium_l, c_p_sodium_s, c_p_steel  # original wick cp

all_params = get_all_params()
mesh_params = get_param_group('mesh')
dimensions = get_param_group('dimensions')
parameters = get_param_group('parameters')
constants = get_param_group('constants')
vc_properties = get_vc_properties()
steel_properties = get_steel_properties()
wick_properties = get_wick_properties()
sodium_properties = get_sodium_properties()
L_total = all_params['L_e'] + all_params['L_a'] + all_params['L_c']

mesh, cell_types = generate_composite_mesh(mesh_params, dimensions)
r_face, z_face = mesh.faceCenters
r_cell, z_cell = mesh.cellCenters
T = CellVariable(name="Temperature", mesh=mesh, value=all_params["T_amb"], hasOld=False)
T_amb = parameters['T_amb']
h = 5.0

vc_cells = (r_cell < dimensions['R_vc'])
vc_evap_cond_cells = vc_cells & ((z_cell < dimensions['L_e']) | (z_cell > (dimensions['L_e'] + dimensions['L_a'])))
vc_adiabatic_cells = vc_cells & ((z_cell > dimensions['L_e']) & (z_cell < dimensions['L_e'] + dimensions['L_a']))
wick_cells = ((dimensions['R_vc'] < r_cell) & (r_cell < dimensions['R_wick']))
wall_cells = (r_cell > dimensions['R_wick'])
wall_evap_adia_cells = wall_cells & ((z_cell < dimensions['L_e'] + dimensions['L_a']))
wall_cond_cells = wall_cells & (z_cell > (dimensions['L_e'] + dimensions['L_a']))

vc_faces = (r_face <= dimensions['R_vc'])
vc_evap_cond_faces = vc_faces & ((z_face < dimensions['L_e']) | (z_face > (dimensions['L_e'] + dimensions['L_a'])))
vc_adiabatic_faces = vc_faces & ((z_face > dimensions['L_e']) & (z_face < dimensions['L_e'] + dimensions['L_a']))
wick_faces = ((dimensions['R_vc'] < r_face) & (r_face < dimensions['R_wick']))
wall_faces = (r_face > dimensions['R_wick'])

k = vc_properties['thermal_conductivity'](T.faceValue, mesh, 'evap_cond', sodium_properties, dimensions, parameters, constants) * (vc_evap_cond_faces) \
    + vc_properties['thermal_conductivity'](T.faceValue, mesh, 'adiabatic', sodium_properties, dimensions, parameters, constants) * (vc_adiabatic_faces) \
    + wick_properties['thermal_conductivity'](T.faceValue, sodium_properties, steel_properties, parameters) * (wick_faces) \
    + steel_properties['thermal_conductivity'](T.faceValue) * (wall_faces)
cp = vc_properties['specific_heat'](T) * (vc_evap_cond_cells) \
    + vc_properties['specific_heat'](T) * (vc_adiabatic_cells) \
    + (parameters['porosity_wick'] * get_c_p_Na_i(T, sodium_properties, parameters, c_p_sodium_l(T), c_p_sodium_s(T)) + (1 - parameters['porosity_wick']) * c_p_steel(T)) * (wick_cells) \
    + steel_properties['specific_heat'](T) * (wall_cells)
rho = vc_properties['density'](T) * (vc_evap_cond_cells) \
    + vc_properties['density'](T) * (vc_adiabatic_cells) \
    + wick_properties['density'](T, sodium_properties, steel_properties, parameters) * (wick_cells) \
    + steel_properties['density_evap_adia'](T) * (wall_evap_adia_cells) \
    + steel_properties['density_cond'](T) * (wall_cond_cells)

faces_evaporator = (mesh.facesRight & ((z_face < dimensions['L_input_right']) & (z_face > dimensions['L_input_left'])))
faces_condenser = (mesh.facesRight & (z_face > (dimensions['L_e'] + dimensions['L_a'])) & (z_face < L_total))
q = parameters['Q_input_flux']

Gamma = FaceVariable(mesh=mesh, value=k)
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
b = FaceVariable(mesh=mesh, value=k, rank=0)
g = FaceVariable(mesh=mesh, value=h*T_amb, rank=0)
RobinCoeff = faces_condenser * k * n / (dPf.dot(a) + b)
evap_source = (faces_evaporator * (q/k)).divergence
eq = (TransientTerm(coeff=cp*rho, var=T) == DiffusionTerm(coeff=Gamma, var=T) + (RobinCoeff * g).divergence
      - ImplicitSourceTerm(coeff=(RobinCoeff * a.dot(n)).divergence, var=T)
      + evap_source)
T.setValue(T_amb)
