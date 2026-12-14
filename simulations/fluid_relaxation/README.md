# Time-dependent fluid relaxation (exploratory)

An alternative to the shooting method: evolve the time-dependent continuity
and momentum equations of both species, with an artificial drag term, and let
the system relax towards hydrostatic equilibrium. See
[`docs/model.md`](../../docs/model.md#2-time-dependent-fluid-relaxation).

```bash
python density_relaxation.py
```

Status: exploratory. As saved, the run develops a grid-scale instability near
the outer boundary after a few hundred steps. The issues listed below
contribute to it, and so does the explicit forward-difference scheme; the
usual remedies would be upwind or flux-conservative differencing, a
CFL-limited time step and implicit drag. The equilibrium profiles used in the
project come from the shooting solvers in
[`two_fluid_equilibrium/`](../two_fluid_equilibrium).

## Known issues

The code is kept exactly as it was used in the research. Issues found
afterwards, all in `density_relaxation.py`:

- **Initial profiles are swapped (lines 107–108).** `nh` is initialised with
  the light mass `ml` and `nl` with the heavy mass `mh`, so the species start
  from each other's equilibrium profile.
- **Outer boundary has the wrong sign (lines 145–146).** The last cell is set
  to `n[N-2] + (GM/r²) m n dr`. Hydrostatic balance needs a minus sign (density
  falling outward), so the boundary pushes density up instead.
- **Enclosed charge uses the wrong index (line 91).** `Qenc()` sums
  `nh_data[i] - nl_data[j]`, where `j` is the global cell index of the main
  loop. It should be `nl_data[i]`.
- **Dark magnetic force is missing 1/r² (lines 131–132).** The momentum update
  uses `FQ / m`, while the force from the enclosed charge is
  `g_D² Q_enc / (m r²)`.

The last two only matter when `gD` is non-zero; the saved run uses `gD = 0`.
