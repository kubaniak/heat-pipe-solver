"""RMS error of simulated outer-wall temperature vs. the Faghri thermocouples; front positions.
Usage: python errors.py A_orig D_full ..."""
import os, sys, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
SP = os.path.join(HERE, "results"); REPO = os.path.join(HERE, "..", ".."); names = sys.argv[1:]
exp = {1038: "Faghiri_17_3.csv", 1998: "Faghiri_33_3.csv", 2958: "Faghiri_49_3.csv"}
print(f"{'variant':14} {'RMS err all [K]':>16} {'RMS 17.3':>9} {'RMS 33.3':>9} {'RMS 49.3':>9} {'hot-end bias [K]':>17} {'front z@500K 17/33/49 [m]':>28}")
for n in names:
    d = np.load(f"{SP}/res_{n}.npz"); times = list(d["times"])
    errs, per, bias, fronts = [], [], [], []
    for t, f in exp.items():
        if not any(abs(x - t) < .05 for x in times): per.append(np.nan); continue
        i = int(np.argmin([abs(x - t) for x in times])); Tw = d["T_wall"][i]; z = d["z_wall"]
        df = pd.read_csv(f"{REPO}/Faghri_Data/{f}")
        e = np.interp(df["x"], z, Tw) - df["y"]; errs += list(e); per.append(np.sqrt(np.mean(e**2)))
        bias.append(e[0])
        hot = np.where(Tw > 500)[0]; fronts.append(z[hot.max()] if len(hot) else np.nan)
    print(f"{n:14} {np.sqrt(np.mean(np.square(errs))):16.1f} " + " ".join(f"{p:9.1f}" for p in per)
          + f" {np.mean(bias):17.1f} {'/'.join(f'{x:.2f}' for x in fronts):>28}")
# experimental front (linear interpolation of 500 K crossing)
for t, f in exp.items():
    df = pd.read_csv(f"{REPO}/Faghri_Data/{f}"); x, y = df["x"].values, df["y"].values
    j = np.where((y[:-1] >= 500) & (y[1:] < 500))[0][0]
    print(f"experiment {t/60:.1f} min: 500 K crossing at z ≈ {x[j] + (500-y[j])*(x[j+1]-x[j])/(y[j+1]-y[j]):.2f} m (from {x[j]:.2f}/{x[j+1]:.2f} m thermocouples)")
