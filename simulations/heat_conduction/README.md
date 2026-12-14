# Heat transport into a dark sector with a growing phase boundary

A lumped 1-D model of how heat produced in the solar core flows outward and
into a dark sector. The Sun is a conducting rod with core heating and
radiative (T⁴) loss at the surface. The dark sector absorbs heat at the core
and returns it at its edge, and its region (the phase boundary) grows whenever
its temperature would exceed a critical value. See
[`docs/model.md`](../../docs/model.md#4-heat-transport-with-a-growing-phase-boundary).

![Temperature of the Sun (bottom row) and the dark sector (top row) as the boundary grows](../../docs/figures/heat_conduction.gif)

```bash
python growing_phase_boundary.py
```

The default run takes 10⁶ explicit time steps and then plays the animation.
Lower `Nstep` (keeping `dt` small enough for stability) for a quicker look.
