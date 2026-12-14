# Two-fluid equilibrium of a dark plasma in the Sun

Steady-state radial density profiles of two dark species with opposite dark
magnetic charge (heavy $n_h$, light $n_l$) trapped in the Sun's gravity and
coupled through their own dark magnetic field. Each profile is fixed by an
unknown central density, so the problem is a two-parameter shooting problem
with an integral constraint (each species must contain $N$ particles). See
[`docs/model.md`](../../docs/model.md#1-two-fluid-hydrostatic-equilibrium) for
the equations.

![Solution compared with the uncoupled limit](../../docs/figures/two_fluid_profiles.png)

## Scripts, in the order they were developed

| Script | Method |
|---|---|
| `shooting_euler_scan.py` | Forward-Euler shooting; log-grid scan over (n_l(0), n_l/n_h); divergence penalty |
| `rk4_single_species_prototype.py` | RK4 test on a single species with a regular start at the origin |
| `shooting_rk4_scan.py` | Coupled RK4 shooting with the fitted solar density; 2-D scan plus one zoomed rescan |
| `adaptive_search_v1.py` | Compass search with step refinement and continuation in the coupling g_D; estimates the kinetic-mixing parameter from coronal collision rates |
| `adaptive_search_v2.py` | Same, searching along the density ratio, which follows the low-error valley |
| `divergence_maps/1_full_scan.py` | Classifies every trial by how it diverges and maps the classes |
| `divergence_maps/2_zoom_in.py` | Same map on a narrower window |
| `divergence_maps/3_zoom_in_with_error.py` | Adds the particle-number error inside the valid band |
| `divergence_maps/4_locate_minimum.py` | Marks and prints the best central densities |
| `divergence_maps/5_plot_solution.py` | Plots the solution for those central densities |
| `divergence_maps/early/` | First version of the divergence-map workflow (3 × 3 perturbation grid, first case maps) |

The scripts keep the parameters they had at the end of the research. With
those settings, `shooting_rk4_scan.py`, `adaptive_search_v1.py` and the
`divergence_maps/` workflow converge (particle-number errors of 0.6 %, 0.2 %
and 1.6 %). `shooting_euler_scan.py` (coarse `Nstep = 100`) does not, and
`adaptive_search_v2.py` did not reach `max_error` within 30 minutes. These two
document intermediate stages of the method development.

## Known issues

The code is kept exactly as it was used in the research. Issues found
afterwards:

- **RK4 fourth stage uses the wrong slope for n_l.** In `rk_update()`, the
  last stage for the heavy species is evaluated at `nl_ + knh3 * dr`; it should
  be `nl_ + knl3 * dr`. The integrator still runs, but the step is no longer
  formally 4th-order accurate. The line appears in every RK4-based script:

  | File | Line |
  |---|---|
  | `shooting_rk4_scan.py` | 107 |
  | `adaptive_search_v1.py` | 115 |
  | `adaptive_search_v2.py` | 104 |
  | `divergence_maps/1_full_scan.py` | 104 |
  | `divergence_maps/2_zoom_in.py` | 99 |
  | `divergence_maps/3_zoom_in_with_error.py` | 99 |
  | `divergence_maps/4_locate_minimum.py` | 100 |
  | `divergence_maps/5_plot_solution.py` | 95 |
  | `divergence_maps/early/perturbation_grid.py` | 97 |
  | `divergence_maps/early/mesh_analysis.py` | 94 |
  | `divergence_maps/early/manual_zoom_in.py` | 100 |
  | `divergence_maps/early/minimum_error.py` | 100 |

- **`shooting_euler_scan.py` is saved with a coarse grid** (`Nstep = 100`,
  line 37), so its best trial diverges (printed error ≈ 9.7). The notes used
  `Nstep = 10000`.

## Running

```bash
python shooting_rk4_scan.py
```

Every script is self-contained: physical parameters (`mh_phy`, `ml_phy`, `N`,
`gD`) and numerical parameters (`N_grid`, `N_scan`, tolerances) are set at the
top of the file. The `divergence_maps/` scripts are meant to be used in
sequence: copy the window you want from one map into the `*_lower` /
`*_upper` parameters of the next, then copy the printed best `nstart` into
`5_plot_solution.py`.

![Divergence classes over the plane of central densities](../../docs/figures/divergence_map.png)

*Divergence classes for every pair of central densities (1–4: which species
leaves the physical bounds and in which direction, 5: excluded n_l ≥ n_h).
The solution lies on the narrow boundary between classes, which is why grid
scans and naive rescans struggled.*
