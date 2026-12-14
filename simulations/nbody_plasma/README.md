# N-body simulation of the dark plasma

Particle-level check of the fluid picture: heavy "north" and light "south"
dark magnetic monopoles in the Sun's gravity, with pairwise Coulomb-like
interactions, stochastic thermalisation with the solar plasma and a reflecting
wall at 2 R☉. See [`docs/model.md`](../../docs/model.md#3-n-body-dark-plasma).

![Radial density, central-density history and sample trajectories](../../docs/figures/nbody.png)

## Running

Run from this folder. The scripts save and load their checkpoint (`*.npy`) in
the current directory:

```bash
python nbody_initial_run.py     # random initial state, first segment, writes checkpoint
python nbody_continue_run.py    # resume from checkpoint, append history (repeat as needed)
```

Between segments you can change the coupling `gD` (or `Nstep`, `p`) in
`nbody_continue_run.py`, for example to see how increasing the dark magnetic
force reshapes the distribution. Force evaluation is a direct O(N²) sum in pure
Python, so N ≈ 100 particles per species and ~10³ steps take a few minutes.

## Known issues

The code is kept exactly as it was used in the research. Issue found
afterwards:

- **Wrong force component for the z-acceleration of north poles.** `azN[j]`
  adds the dark magnetic term `amNy[j]` (y-component) instead of `amNz[j]`, in
  `nbody_initial_run.py` line 269 and `nbody_continue_run.py` line 215. Gravity
  is unaffected, and so are south poles (`azS` correctly uses `amSz`). The
  magnetic force on north poles along z is therefore wrong whenever `gD` is
  non-zero.
