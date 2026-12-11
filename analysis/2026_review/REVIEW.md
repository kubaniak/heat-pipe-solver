# Review of the heat-pipe solver (December 2026)

A review of the thesis code, triggered by GitHub issue #11. It covers what the
model does, the bugs found, a check of the issue, and whether the approach
could have worked. All numbers were produced by the scripts in this folder;
see *Reproducing* at the end.

## TL;DR

* **Issue #11 is correct.** The heater source is `(faces_evaporator * (q/k)).divergence`.
  Dividing by the wall conductivity injects **9.30 W instead of 119.07 W**
  (falling to ≈6 W as the steel heats up). Every number in the issue reproduces
  exactly.
* **A second bug, independent of the first, would also have stopped the model working**:
  `Gamma = FaceVariable(mesh=mesh, value=k)` stores a *frozen copy* of the
  conductivity at the initial 290 K. The diffusion term never sees the
  temperature-dependent conductivity. In particular the vapor core keeps
  k ≈ 6.5·10⁻¹⁰ W/m·K forever, so **the vapor never transports heat and the device
  behaves like a solid steel/sodium rod, not a heat pipe.** The property plots
  hid this, because they plot `k.value`, which *does* update.
* **Fixing those two is enough.** The model goes from a 231 K RMS error
  (it never gets above 421 K) to a 35 K RMS error. It shows the measured
  near-isothermal hot zone and puts the front between the same thermocouples
  as the experiment at 17, 33 and 49 min (see *Results*). **The approach was
  sound; the thesis failed on implementation bugs, not on the idea.**
* Further issues: the shipped `main.py` no longer starts (an import broken by
  the clean-up commit). With current FiPy (4.x, SciPy backend) the default
  linear solver silently freezes the solution after ~19 s of simulated time.
  There is no radiation at the condenser, the sonic limit is dead code, the
  wick heat capacity is mixed incorrectly, and the vapor conductivity uses
  absolute enthalpies.

## 1. What the model is

A 2D axisymmetric (r, z) transient **conduction** model of the Faghri sodium/stainless-steel
heat pipe during frozen start-up. The pipe is 0.982 m long: evaporator 0.502 m, adiabatic 0.188 m,
condenser 0.292 m; outer radius 13.35 mm. It is solved with FiPy on a
500 × (1 + 2 + 6) cylindrical grid. The heat-pipe physics is folded into
temperature-dependent *effective* properties:

* **Vapor core:** effective conductivity from (Poiseuille flow + free-molecular
  Knudsen flow) × Clausius–Clapeyron. It is ~10⁻⁹ W/m·K at 290 K, ~1 at 550 K and
  ~10³–10⁴ at 700–750 K. This steep switch-on is what makes a sharp "hot front"
  travel down the pipe.
* **Wick:** sodium/steel mixture, apparent heat capacity for melting (±0.5 K window),
  Maxwell-type conductivity.
* **Wall:** steel. In the evaporator and adiabatic sections ρc_p is doubled
  (`rho + 3.75e6/c_p`), matching Riccardo's STAR-CCM+ set-up.
* **Boundaries:** 26.77 kW/m² over the heater (z = 0.02–0.073 m, 119 W). The condenser
  has convection with h = 5 W/m²K. Everything else is adiabatic.

This is the kind of "effective conductivity" conduction model that Cao & Faghri
used for frozen start-up. It is a legitimate modelling approach for this
problem (see section 5).

## 2. Issue #11: verdict, it is correct

`check_issue11.py` reproduces every number in the issue:

| quantity | issue | reproduced |
|---|---|---|
| heated area (27 faces, ×2π) | 0.0044480 m² | 0.0044480 m² |
| q·A | 119.073 W | 119.073 W |
| ∫ implemented source dV | 9.29665 W | 9.29665 W |
| stored-heat rate, first step | 9.29665 W | 9.29665 W |
| max ΔT first step, as shipped → fixed | 0.0442 → 0.5665 K | 0.0442 → 0.5665 K |

(FiPy's cylindrical meshes report areas and volumes *per radian*, so a 2π factor
appears when integrating. It cancels in the equation.)

**Where the bug came from.** `verification_examples.py`, Example 3, uses
`T.faceGrad.constrain(q/k, …)`. That is correct, because a *gradient*
constraint needs q/k. The `q/k` was then carried over into the *divergence
source* form, where the term enters the energy equation directly and must be
the heat flux q. Example 5 validated the divergence form with **D = 1**, where
q and q/D are the same number, so the verification could not catch it.

**Fix:** `+ (faces_evaporator * q).divergence`. For the outer `facesRight` the scalar form is
already oriented inward-positive; `(faces_evaporator * q * n).divergence` gives
the same 119.07 W.

## 3. Bugs and problems found

Severity: **critical** = by itself prevents meaningful results;
**high** = wrong or unreproducible results; **medium** = physics error with real
but bounded impact; **low** = latent or cosmetic.

| # | Sev. | Where | Problem | Effect | Fix (in this branch) |
|---|---|---|---|---|---|
| 1 | critical | `main.py` heater source | `q/k` instead of `q` (issue #11) | 9.3 W instead of 119 W, i.e. 7.8 % of the power | use `q` |
| 2 | critical | `main.py` `Gamma = FaceVariable(value=k)` (also `b`) | `FaceVariable(value=expr)` **copies the value** at t = 0 | conductivity frozen at 290 K; vapor core k ≈ 6.5e-10 forever, so no heat-pipe action is possible | `Gamma = k * (~faces_condenser)`, `b = k` |
| 3 | high | solver call | FiPy ≥ 4 + SciPy: `LinearLUSolver` default tolerance 1e-5. When the initial-guess residual is already below it, the solver returns **without solving** | as shipped, T freezes after ~19 s of simulated time and >50 % of the injected energy vanishes | pass `solver=LinearLUSolver(tolerance=1e-15)` |
| 4 | high | `main.py` line 4 | `from utils import …` broke when `utils.py` moved to `utils/` in "Cleanup Part 1" | shipped `main.py` exits with `ImportError` | `from utils.utils import …` |
| 5 | medium | condenser BC | radiation missing although `emissivity = 0.645` is in the config. At 600–700 K radiation is 3–4× the h = 5 convection | no effect inside the 49 min experimental window (the hot front has not reached the condenser), but the long-time state is wrong: convection alone would need ≈1260 K to reject 119 W | linearised εσ(T⁴−T∞⁴) sink added |
| 6 | medium | `k_eff_vc` | sonic limit code sits **after `return`** (unreachable); it also references an undefined `end_cap_mask` and uses the universal R = 8.314 instead of R/M (sound speed off by √M, limit ~7× too low) | the experiment was reported sonic-limited in air. Q_sonic(T) = 119 W at **≈685 K**, the measured plateau temperature | tested as variants E/G (`sim.py --sonic`); not enabled in `main.py` |
| 7 | medium | `k_eff_vc` | evap/cond uses `enthalpy_liquid(T)·h_fg`. The deleted 1D code (`src/1d/k_eff.py`) documents this factor as *"h_l: Latent heat (for evaporator/condenser)"*, so the symbol h_l (latent heat) was implemented as the liquid **enthalpy**. The adiabatic section uses `h_v·h_fg`, where the Poiseuille/Knudsen × Clausius–Clapeyron derivation gives `h_fg²` | at 700 K the evap/cond k is 6.7× too low (h_l/h_fg ≈ 0.15). An absolute enthalpy also depends on an arbitrary reference state | left as is; tested as variant `--hfg2` |
| 8 | medium | `c_p_eff_wick` × `rho_eff_wick` | volume-weighted c_p times volume-weighted ρ ≠ Σεᵢρᵢc_pᵢ | wick ρc_p +50 %, latent heat ×3.2. Small globally (the wick holds ~5 % of the thermal mass) | mass-weighted c_p |
| 9 | low | `mesh.py` `cell_types` | r and z swapped (`x, y = mesh.cellCenters` on a cylindrical grid gives x = r) | 4446 "wall" cells instead of 3000; unused by `main.py` | use `r, z` |
| 10 | low | face masks | the wick/wall interface face lands at r = 0.011199999999999998 < R_wick only by round-off. If it rounded the other way it would belong to no region and get **k = 0** | latent: a mesh change could decouple wall and wick | masks with tolerance |
| 11 | low | time integration | apparent heat capacity with a 1 K window, coefficients lagged, one sweep per step | a cell can step over the melting window and skip latent heat | use an enthalpy formulation or sweeps / smaller dt |
| 12 | low | `main.py` | `t_end`/`dt` hard-coded (101 s, 0.1 s); `simulation` block in config ignored; profile time labels are the step *start* time | confusion only | – |

The extra 3.75·10⁶ J/m³K wall heat capacity in the evaporator and adiabatic sections
(`rho_eff_steel`) is undocumented, but it matches Riccardo's STAR-CCM+ data
(15 700 vs 7 900 kg/m³). It is probably a stand-in for heater, insulation or guard
mass. A lumped energy balance of the experiment (119 W × 2958 s ≈ 352 kJ against
≈0.55 m of pipe at ≈+410 K × 1375 J/m·K ≈ 310 kJ, plus the front) is consistent
with it. It is a calibration knob and should be stated as one.

## 4. Results: does the corrected model reproduce the experiment?

Four 3000 s runs on the original mesh and time step (dt = 0.1 s), each adding
one fix (`sim.py`, results in `results/`). All runs close the energy balance
to the printed precision (E_in = E_stored + losses).

![before/after](before_after.png)

| variant | what changes | max wall T (experiment: hot-end thermocouple) at 17.3 / 33.3 / 49.3 min | RMS error vs. 23 thermocouples | hot-end bias | 500 K front at 17.3 / 33.3 / 49.3 min |
|---|---|---|---|---|---|
| A | as shipped | 355 / 390 / 421 K | **231 K** | −319 K | never reaches 500 K |
| B | issue #11 fixed, k still frozen | 1134 / 1664 / **2096 K** | 386 K | +879 K | 0.12 / 0.18 / 0.22 m |
| C | #11 + live k | 718 / 734 / 742 K | 45 K | +24 K | 0.20 / 0.39 / 0.57 m |
| D | C + condenser radiation + wick ρc | 718 / 735 / 742 K | **35 K** | +24 K | 0.21 / 0.40 / 0.60 m |
| experiment | | 686 / 710 / 718 K | – | – | between 0.12–0.27 m / ≈0.40 m (526 K at 0.405 m) / just before 0.60 m (358 K at 0.60 m) |

What this shows:

* **A** is the thesis result: a slow conductive warm-up that never comes close
  to the measurements.
* **B** shows that the two critical bugs mask each other. Fixing only the issue's
  bug gives the full 119 W, but with the vapor still "frozen" off the heat cannot
  leave the 5 cm heater zone. The wall goes past the melting point of steel. Anyone
  who tried only this fix would have concluded the model is even worse.
* **C/D**: with both fixed, the model shows a nearly isothermal hot zone with a sharp
  front, as in the experiment. The front positions agree within the thermocouple
  spacing at all three times, and the RMS error falls from 231 K to 35 K. Most of
  the remaining error is (i) the plateau being ~20–35 K too hot, and (ii) points
  that sit on the steep front, where a 1–2 cm position error is a 100–200 K
  temperature error.
* Condenser radiation does not matter inside the experimental window, because
  the front has not reached the condenser at z = 0.69 m yet. It matters for anything later.

The full set of variants, including frozen-k-only:

![all variants](compare_batch1.png)

### Sensitivity to the two open physics questions (items 6 and 7)

![sensitivity](sensitivity.png)

| variant | change relative to D | RMS error | hot-end bias | 500 K front at 17.3 / 33.3 / 49.3 min |
|---|---|---|---|---|
| D | – | 35 K | +24 K | 0.21 / 0.40 / 0.60 m |
| E | + sonic-limit cap on axial vapor flux | 34 K | +25 K | 0.21 / 0.40 / 0.59 m |
| F | + latent heat h_fg in place of the liquid enthalpy in k_vc (`--hfg2`) | 67 K | −13 K | 0.23 / 0.44 / 0.63 m |
| G | + both | 74 K | −4 K | 0.22 / 0.42 / 0.62 m |

* **The time step is converged.** Halving dt to 0.05 s changes the outer-wall temperature at 17.3 min by at most 0.29 K
  (`H_full_dt005`).
* **E:** with the low evaporator conductivity from item 7, the viscous k_eff is
  the bottleneck and the sonic cap hardly ever binds.
* **F/G:** using the latent heat, as the 1D code documented, removes the
  plateau bias (−13 K and −4 K). G, which adds the sonic limit the experiment
  was reported to hit, gives the flattest plateau. It sits on the
  thermocouples at 33 and 49 min (≈690–710 K). The fronts then run ~2–4 cm
  ahead of the experiment. That is energy conservation at work: a cooler hot zone stores
  less energy per metre, so the same 352 kJ covers more pipe. The likely cause
  is the model's energy budget. Evaporator and adiabatic sections are perfectly
  insulated, and the extra 3.75·10⁶ J/m³K wall heat capacity is an
  undocumented assumption. A few watts of insulation loss would pull the
  front back. The RMS number is dominated by the 2–3 points that sit on the
  steep front, so F/G score worse on RMS even though their plateau is better.
* **Bottom line:** once bugs 1 and 2 are fixed, all physically reasonable
  variants agree with the experiment to within roughly ±30 K on the plateau
  and ±4 cm on the front. That is the expected accuracy of an
  effective-conductivity model, and it is far from the 300 K gap that the thesis
  code showed.

## 5. Was the approach a good idea? Was it possible?

**Yes, the approach was reasonable, and it was possible.**

* The physics of a frozen sodium start-up is dominated by one strongly nonlinear
  effect. Sodium vapor goes from free-molecular (no transport) to continuum
  (enormous transport) over ~150 K, so a hot zone forms that is almost
  isothermal and has a sharp front, and the front advances as the zone
  heats more pipe. A conduction model with an effective vapor conductivity
  that rises by ~13 orders of magnitude between 290 K and 750 K reproduces
  exactly this behaviour (it is a nonlinear-diffusion "wave"). Cao & Faghri
  modelled this start-up and report good agreement with the same experiment.
  Riccardo's STAR-CCM+ model used the same idea.
* A 2D axisymmetric conduction model with 4 500 cells is cheap. The corrected model
  simulates the 50 min experiment in ~20 min on one core.
* The limitations are known and bounded. The model has no explicit vapor
  dynamics, so the **sonic limit**, which sets the plateau temperature in this
  experiment, must be added as a cap. It also has no capillary limit or wick
  dry-out, no non-condensable gas, and isotropic k in the vapor. None of these
  invalidate the approach for reproducing the Faghri start-up profiles at
  the ±20–30 K level.

**What went wrong was the implementation, and the way it was checked:**

1. **Two independent critical bugs, each sufficient on its own.** Bug 1 starved the
   pipe of power (9 W, ~8 % of 119 W). Bug 2 removed the heat-pipe effect
   entirely. With both present, the plots show a slow, purely conductive warm-up
   (≈420 K after 47 min instead of ≈700 K after 17 min). That output looks
   "physically plausible", which is why it was hard to diagnose. Fixing only one
   bug does not help: with only bug 1 fixed, the heater region overheats
   (> 840 K after 10 min, ≈2100 K after 49 min) because nothing carries the heat away.
2. **The verification examples tested the pieces with constants, never the combination.**
   Example 5 used D = 1, so q and q/D could not be told apart. Examples 1 and 2 built the
   Robin-BC `Gamma` from a *constant* k, so the frozen-copy semantics could not show up.
   Examples 7 and 9 used T-dependent k directly, without `FaceVariable(value=…)`. The
   bugs live exactly in the seams between verified examples.
3. **No global energy balance.** Integrating the source term once (9.3 W vs 119 W)
   or comparing ∫ρc_pΔT dV with Q·t catches bug 1 immediately. Printing
   `Gamma.value` next to `k.value` catches bug 2. Most of the commit history
   ("problem identified: c_p is wrong", property-vs-Riccardo plots) went into
   material properties, which were mostly fine.
4. **The comparison target was partly the wrong one.** Matching property profiles
   to Riccardo's data checks the property *functions*, not the solver. The
   decisive comparison is wall temperature against experiment, together with an
   energy balance.
5. **FiPy made these bugs easy to write.** It has no first-class flux or Robin BC.
   The documented recipes rely on `FaceVariable(value=…)`, which silently snapshots
   expressions, and on `.divergence` of a face field, whose meaning, a flux and
   not a gradient, is not obvious. Its default solver tolerance changed between
   versions. For a single-PDE problem like this, a small hand-written
   finite-volume code (1D axial with lumped radial resistances, or 2D) in
   NumPy/SciPy would have been more transparent. FiPy is workable once these
   traps are known.

## 6. Suggested next steps

1. Keep fixes 1–4 (this branch). They are needed for any meaningful run.
2. Fix the enthalpy factor in `k_eff_vc` (latent heat, not liquid enthalpy; check
   the adiabatic `h_v` against the source paper). Add the sonic limit as a cap on
   the axial vapor flux, using R/M; see `sim.py --hfg2 --sonic` for a working
   version. Together they give the correct plateau temperature (variant G).
3. Then calibrate the energy budget against the *front position*: insulation
   losses from the evaporator and adiabatic sections, and the justification for
   the extra 3.75·10⁶ J/m³K wall heat capacity.
4. Add two permanent tests: (a) the integrated heater source equals Q_input; (b)
   the energy balance E_in = E_stored + E_lost holds to ~1e-6 over a few hundred steps.
5. Pin the environment (FiPy version) and always pass an explicit solver and tolerance.

## Reproducing

```bash
conda env create -f environment.yml && conda activate fipy-env   # or: pip install fipy numpy scipy matplotlib pandas
cd analysis/2026_review
python check_issue11.py      # issue #11 numbers
python check_gamma.py        # frozen-conductivity bug
python check_solver.py       # default-solver stall (FiPy 4 / SciPy)
python check_faces.py        # interface-face assignment
python check_props.py        # property tables, wick rho*cp
python sim.py --name A_orig                                     # as shipped (with a tight solver tolerance)
python sim.py --name C_src_k --fix-source --live-k              # the two critical fixes
python sim.py --name D_full --fix-source --live-k --radiation --fix-wick-cp
python sim.py --name E_sonic      --fix-source --live-k --radiation --fix-wick-cp --sonic
python sim.py --name F_hfg2       --fix-source --live-k --radiation --fix-wick-cp --hfg2
python sim.py --name G_sonic_hfg2 --fix-source --live-k --radiation --fix-wick-cp --sonic --hfg2
python sim.py --name H_full_dt005 --fix-source --live-k --radiation --fix-wick-cp --dt 0.05 --t-end 1038
python errors.py A_orig B_src C_src_k D_full E_sonic F_hfg2 G_sonic_hfg2   # RMS / bias / fronts
python plot_compare.py before_after.png --ylim=260,800 "A_orig=As shipped" "D_full=Bugs fixed"
```

Each 3000 s run takes ~20 min on one core (4 500 cells, dt = 0.1 s).
The `.npz` results of all runs are in `results/`, so the plots and
`errors.py` work without re-running.

`setup_orig.py` and `sim.py` (with no flags) pin the *original* formulas so the
as-shipped behaviour can still be reproduced after the fixes in `src/2d`.
