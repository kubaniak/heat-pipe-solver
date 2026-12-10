import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "2d"))
import sys; import numpy as np
from material_properties import *
from params import get_param_group
dims = get_param_group('dimensions'); par = get_param_group('parameters'); con = get_param_group('constants')
Na = get_sodium_properties(); st = get_steel_properties()
Ts = np.array([290., 350., 371., 400., 450., 500., 550., 600., 650., 700., 750., 800., 900.])
print(f"{'T':>5} {'P_sat[Pa]':>10} {'rho_v':>10} {'cp_v':>9} {'cv_v':>9} {'k_vc_ec':>10} {'k_vc_ad':>10} {'k_hfg^2':>10} {'h_l/h_fg':>8}")
for T in Ts:
    kec = k_eff_vc(T, None, 'evap_cond', Na, dims, par, con)
    kad = k_eff_vc(T, None, 'adiabatic', Na, dims, par, con)
    # same formula, but with latent heat h_fg in place of absolute enthalpy
    M, R, Rv = par['M_g_sodium'], con['R'], dims['R_vc']
    P, mu, hfg = P_sat_sodium(T), mu_sodium_v(T), h_vap_sodium(T)
    base8 = Rv**2*P/8/mu + (2*Rv/3)*np.sqrt(8*R*T/(np.pi*M))
    khfg = base8*hfg*hfg*M**2*P/(R**2*T**3)
    print(f"{T:5.0f} {P:10.3g} {rho_sodium_v(T):10.3g} {c_p_sodium_v(T):9.4g} {c_v_sodium_v(T):9.4g} {kec:10.3g} {kad:10.3g} {khfg:10.3g} {h_l_sodium(T)/hfg:8.3f}")

print("\nWick volumetric heat capacity (J/m^3K): code rho_eff*cp_eff vs correct sum(eps_i rho_i cp_i)")
for T in [300., 360., 370.98, 400., 600., 800.]:
    code = rho_eff_wick(T, Na, st, par) * c_p_eff_wick(T, Na, st, par)
    eps = par['porosity_wick']
    rNa = get_rho_Na_i(T, par, rho_sodium_l(T), rho_sodium_s(T))
    cNa = get_c_p_Na_i(T, Na, par, c_p_sodium_l(T), c_p_sodium_s(T))
    correct = eps*rNa*cNa + (1-eps)*rho_steel(T)*c_p_steel(T)
    print(f"  T={T:7.2f}  code={code:10.4g}  correct={correct:10.4g}  ratio={code/correct:.2f}")

print("\nSteel wall rho*cp (evap/adia uses rho_eff_steel = rho + 3.75e6/cp):")
for T in [300., 700.]:
    print(f"  T={T}: cond rho*cp={rho_steel(T)*c_p_steel(T):.4g}  evap/adia rho*cp={rho_eff_steel(T)*c_p_steel(T):.4g}")
