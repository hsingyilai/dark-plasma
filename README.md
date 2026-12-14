# Dark Plasma Simulations

Fluid, particle and heat-transport simulations of a hypothetical **dark
plasma trapped inside the Sun**, written in Python (NumPy / Matplotlib) for a
research project on the solar coronal heating problem.

<p align="center">
  <img src="docs/figures/two_fluid_profiles.png" width="46%" alt="Two-fluid equilibrium density profiles">
  <img src="docs/figures/divergence_map.png" width="49%" alt="Divergence map of the shooting problem">
</p>

## Background

The solar corona is heated to more than 10⁶ K while the surface below it is
only about 6000 K. One idea explored in this project is that dark matter
captured by the Sun forms a plasma of two species, heavy and light, carrying
opposite *dark magnetic* charge, and that this plasma can move heat from the
hot core outward. The physics model itself is left out here. This repository
collects the simulations that answer two concrete questions:

1. **Where does the dark plasma sit?** How do two oppositely charged fluids
   arrange themselves in the Sun's gravity and in the field they generate
   themselves? Answered with fluid equations and with a direct N-body
   simulation.
2. **How does heat get into it?** How does heat from the core flow through
   the Sun into a dark sector whose phase boundary grows as it absorbs
   energy?

## Simulations

| Folder | Physics | Numerical methods |
|---|---|---|
| [`two_fluid_equilibrium/`](simulations/two_fluid_equilibrium) | Two-fluid hydrostatic equilibrium with a self-consistent field (Gauss's law) in the solar potential; nonlinear integro-differential boundary-value problem | Nondimensionalisation; shooting method with forward Euler and 4th-order Runge–Kutta; log-grid parameter scans; compass search with step refinement; continuation in the coupling constant; classification and mapping of divergence modes |
| [`nbody_plasma/`](simulations/nbody_plasma) | Two-species particle plasma with attractive and repulsive Coulomb-like interactions, external gravity, coupling to a thermal bath | Direct O(N²) force summation; semi-implicit (symplectic) Euler; Monte Carlo thermalisation; reflecting spherical boundary; rescaled units; checkpoint and restart |
| [`heat_conduction/`](simulations/heat_conduction) | Heat diffusion from a heated core with Stefan–Boltzmann surface loss, coupled to a reservoir with a moving phase boundary | Explicit finite-difference heat equation; energy-based front tracking; animation |
| [`fluid_relaxation/`](simulations/fluid_relaxation) | Time-dependent continuity and momentum equations for both species | Explicit finite differences with artificial damping (exploratory; see its README) |

The equations behind each simulation, and how the solver for the equilibrium
problem evolved from a brute-force scan to a continuation method, are written
up in [**docs/model.md**](docs/model.md).

<p align="center">
  <img src="docs/figures/heat_conduction.gif" width="55%" alt="Heat conduction with a growing dark-sector phase boundary">
  <br><em>Heat conduction model: solar temperature (bottom row) and dark-sector temperature (top row) as the phase boundary grows outward from the core.</em>
</p>

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cd simulations/two_fluid_equilibrium
python shooting_rk4_scan.py
```

Each script is standalone: physical and numerical parameters are set at the
top of the file, and running it produces its figure or animation. Tested
with Python 3.15, NumPy 2.5 and Matplotlib 3.11 (originally written with
Python 3.9).

## Repository layout

```
.
├── docs/
│   ├── model.md               equations, units, numerical methods
│   ├── file_map.md            where each script came from
│   └── figures/
├── simulations/
│   ├── two_fluid_equilibrium/ shooting solvers, adaptive search, divergence maps
│   ├── nbody_plasma/          particle simulation with checkpoint/restart
│   ├── heat_conduction/       1-D heat transport with a growing phase boundary
│   └── fluid_relaxation/      time-dependent fluid equations (exploratory)
└── requirements.txt
```
