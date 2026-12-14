# Where each script came from

The scripts were collected from the original research folders and renamed. The
code is unchanged apart from a descriptive header docstring at the top of each
file. "Notes" refers to the handwritten research notes that document each step.

| Repository file | Original file | Notes |
|---|---|---|
| `simulations/two_fluid_equilibrium/shooting_euler_scan.py` | `Python/Density Wet the Dog/Fluid Approximation.py` | Fluid Approximation |
| `simulations/two_fluid_equilibrium/rk4_single_species_prototype.py` | `Python/Density Wet the Dog/test.py` | Fluid Approximation Runge-Kutta |
| `simulations/two_fluid_equilibrium/shooting_rk4_scan.py` | `Python/Runge-Kutta Wet the Dog/Fluid Approximation Runge Kutta.py` | Fluid Approximation Runge-Kutta |
| `simulations/two_fluid_equilibrium/adaptive_search_v1.py` | `Python/Wet the Dog 3/Wet the Dog 3.py` | Wet the Dog 3 |
| `simulations/two_fluid_equilibrium/adaptive_search_v2.py` | `Python/Wet the Dog 4/Wet the Dog 4.py` | Wet the Dog 4 |
| `simulations/two_fluid_equilibrium/divergence_maps/1_full_scan.py` | `Python/Wet the Dog 5/first scan.py` | Wet the Dog 5 |
| `simulations/two_fluid_equilibrium/divergence_maps/2_zoom_in.py` | `Python/Wet the Dog 5/zoom in.py` | Wet the Dog 5 |
| `simulations/two_fluid_equilibrium/divergence_maps/3_zoom_in_with_error.py` | `Python/Wet the Dog 5/zoom in with error.py` | Wet the Dog 5 |
| `simulations/two_fluid_equilibrium/divergence_maps/4_locate_minimum.py` | `Python/Wet the Dog 5/zoom in with error indicator.py` | Wet the Dog 5 |
| `simulations/two_fluid_equilibrium/divergence_maps/5_plot_solution.py` | `Python/Wet the Dog 5/plot minimum error.py` | Wet the Dog 5 |
| `simulations/two_fluid_equilibrium/divergence_maps/early/perturbation_grid.py` | `Python/Observe the Behavior of Fluid Approximation/Observe Behavior.py` | How Fluid Approximation Explode |
| `simulations/two_fluid_equilibrium/divergence_maps/early/mesh_analysis.py` | `Python/Observe the Behavior of Fluid Approximation/mesh anlysis.py` | How Fluid Approximation Explode |
| `simulations/two_fluid_equilibrium/divergence_maps/early/manual_zoom_in.py` | `Python/Observe the Behavior of Fluid Approximation/manual zoom in.py` | How Fluid Approximation Explode |
| `simulations/two_fluid_equilibrium/divergence_maps/early/minimum_error.py` | `Python/Observe the Behavior of Fluid Approximation/minimum error.py` | How Fluid Approximation Explode |
| `simulations/fluid_relaxation/density_relaxation.py` | `Python/Density Relaxation/Density Relax.py` | Fluid Relaxation |
| `simulations/nbody_plasma/nbody_initial_run.py` | `Python/Dark Matter Distribution Inside Phase Boundary/Distribution.py` | Simulating Trapped DM Distribution |
| `simulations/nbody_plasma/nbody_continue_run.py` | `Python/Dark Matter Distribution Inside Phase Boundary/Redistribute.py` | Simulating Trapped DM Distribution |
| `simulations/heat_conduction/growing_phase_boundary.py` | `Python/Growth of Phase Boundary/Growing Boundary.py` | Growth of Phase Boundary |

Not included: one-off `test.py` / `test2.py` scratch files, an earlier copy of
the RK4 shooting script (`Runge-Kutta Wet the Dog/test.py`), an earlier
parameter set of adaptive search v1 (`Wet the Dog 3/test.py`), the `.npy`
outputs of the N-body run, the Mathematica notebooks (analytic estimates), and
the LaTeX draft.
