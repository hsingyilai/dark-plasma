# Model and numerical methods

This page summarises the equations behind each simulation and the numerical
choices made along the way. Natural units are used throughout
($\hbar = c = k_B = 1$, energies in GeV).

| Quantity | Value used in code |
|---|---|
| Solar radius $R_\odot$ | $3.5\times10^{24}\ \mathrm{GeV^{-1}}$ |
| Core temperature $T_\text{core}$ | $1.3\times10^{-6}\ \mathrm{GeV}$ ($\approx 1.5\times10^{7}$ K) |
| Newton's constant $G$ | $6.8\times10^{-39}\ \mathrm{GeV^{-2}}$ |

Solar density, temperature and electron density are piecewise exponential /
power-law fits (core, convective zone, photosphere, corona) evaluated
analytically inside each script.

---

## 1. Two-fluid hydrostatic equilibrium

Two dark species with opposite dark magnetic charge, heavy ($h$, mass $m_h$)
and light ($l$, mass $m_l$), are treated as isothermal fluids (two-fluid
plasma equations, following Chen's *Introduction to Plasma Physics*):

$$
\nabla\cdot\mathbf B_D = g_D\,(n_h - n_l),\qquad
m_j n_j\Big[\partial_t\mathbf v_j + (\mathbf v_j\cdot\nabla)\mathbf v_j\Big]
= \pm g_D n_j \mathbf B_D - \nabla P_j - m_j n_j \nabla\Phi,
$$

$$
\partial_t n_j + \nabla\cdot(n_j\mathbf v_j) = 0,\qquad P_j = n_j T .
$$

In steady state with spherical symmetry, Gauss's law gives
$B_D = \frac{g_D}{r^2}\int_0^r (n_h-n_l)\,r'^2dr'$, and force balance becomes an
integro-differential equation for each density. With
$z = r/R_\odot$, $n \to n R_\odot^2/T$, $m \to m/T$ and
$M_\text{enc} \to G M_\text{enc}/R_\odot$:

$$
\frac{dn_j}{dz} = \frac{n_j}{z^2}\Big[-m_j M_\text{enc}(z) \pm g_D^2\,Q_\text{enc}(z)\Big],
\qquad Q_\text{enc}(z) = \int_0^z (n_h - n_l)\,z'^2\,dz' ,
$$

or, differentiated once more (the form integrated with RK4),

$$
n_j'' = -m_j n_j\,\rho_\odot(z) + \Big(\frac{n_j'}{n_j} - \frac{2}{z}\Big)n_j' \pm g_D^2\, n_j (n_h - n_l),
\qquad n_j'(0) = 0 ,
$$

with $\rho_\odot \to 4\pi G R_\odot^2 \rho_\odot$. The two central densities
$n_h(0), n_l(0)$ are unknown and fixed by particle-number conservation,

$$
N_j = 4\pi R_\odot T \int_0^{2} n_j\, z^2\, dz = N \quad (j = h, l),
\qquad 4\pi R_\odot T \approx 5.8\times10^{19}.
$$

**Limits.** For $g_D \to 0$ each species follows its own Boltzmann profile in
the gravitational well (heavy one concentrated in the core). For large $g_D$
the plasma becomes quasi-neutral, $n_h \approx n_l$. The interesting regime is
in between, where the dark magnetic field pulls the light species inward and
pushes the heavy one outward.

**Why it is hard.** It is a two-parameter boundary-value problem whose
outward integration is unstable: a small charge imbalance at the centre
produces a field that amplifies itself, so most trial central densities make
one species "explode" (turn upward) or collapse well before $z = 2$. The
valid region in the $(n_l(0), n_h(0))$ plane is a thin diagonal band.

### How the solver evolved

| Step | Script | Idea | What was learned |
|---|---|---|---|
| 1 | `shooting_euler_scan.py` | Forward-Euler shooting; scan a log grid of central densities, minimise $\sqrt{\tfrac{(N_h-N)^2+(N_l-N)^2}{2N^2}}$; recursive zoomed rescans | Rescans get trapped in local minima; scanning the ratio $n_l/n_h$ instead of $n_h$ follows the valley; penalise trajectories by how early they diverge |
| 2 | `rk4_single_species_prototype.py`, `shooting_rk4_scan.py` | 4th-order Runge–Kutta on the 2nd-order form, regular start at $z=0$ | Much better accuracy per grid point than Euler |
| 3 | `adaptive_search_v1.py`, `adaptive_search_v2.py` | Compass (pattern) search with step refinement $s \to \sqrt{s}$, plus **continuation in $g_D$**: solve at small coupling, then raise $g_D$ using the previous solution as the starting guess | Continuation keeps the search inside the valid band as the coupling grows |
| 4 | `divergence_maps/` | Classify every trial by *how* it fails (which species, too high / too low) and map the classes | The class boundaries bracket the true solution; zoom in on them, then minimise the error inside the valid band |
| 5 | `fluid_relaxation/` | Avoid the boundary-value problem entirely: evolve the time-dependent equations with damping until they relax | Alternative route to the same equilibrium |

---

## 2. Time-dependent fluid relaxation

The 1-D spherical continuity and momentum equations are evolved with explicit
finite differences (forward in time, forward difference in space), with an
artificial drag $-b\,v_j$ added to the momentum equation so kinetic energy is
removed and the system settles into hydrostatic equilibrium:

$$
\partial_t n_j = -n_j\,\partial_r v_j - v_j\,\partial_r n_j ,
$$

$$
\partial_t v_j = -v_j\,\partial_r v_j - \frac{T}{m_j}\frac{\partial_r n_j}{n_j} - \partial_r\Phi
\pm \frac{g_D^2}{m_j r^2}\int_0^r (n_h - n_l)\,r'^2dr' - b\,v_j .
$$

---

## 3. N-body dark plasma

The fluid picture is checked with direct particle simulation. In rescaled
units ($\tilde r = r/R_\odot$, $m \to m R_\odot\,(N/N')$, $t \to t/R_\odot$,
where $N$ is the number of simulated particles and $N'$ the physical number)
the equation of motion of north pole $i$ is

$$
\ddot{\mathbf r}_{N,i} = -\frac{dU}{dr}\hat{\mathbf r}
+ \frac{N}{N'}\left[\sum_{j\neq i}\frac{g_D^2}{4\pi m_h}\frac{\mathbf r_{N,i}-\mathbf r_{N,j}}{|\mathbf r_{N,i}-\mathbf r_{N,j}|^3}
- \sum_{j}\frac{g_D^2}{4\pi m_h}\frac{\mathbf r_{N,i}-\mathbf r_{S,j}}{|\mathbf r_{N,i}-\mathbf r_{S,j}|^3}\right],
$$

and likewise for south poles with $N \leftrightarrow S$, $m_h \leftrightarrow m_l$.

* **Integrator:** semi-implicit (symplectic) Euler, velocities capped at $c = 1$.
* **Forces:** direct $O(N^2)$ summation over both species.
* **Coupling to the solar plasma:** each step a particle is re-thermalised to
  the local speed $\sqrt{3T(r)/m}$ with probability $p\,n_e(r)^3\,dt$
  (the heating rate scales as $\omega_p^4 n_e \propto n_e^3$).
* **Boundary:** a reflecting sphere at $r = 2R_\odot$
  ($\mathbf r \to 4\hat{\mathbf r} - \mathbf r$, velocity pointed inward).
* **Checkpointing:** state saved to `.npy`, so runs can be continued and the
  coupling changed between segments.

---

## 4. Heat transport with a growing phase boundary

A lumped 1-D model of how heat from the core flows through the Sun and into a
dark sector. The Sun is a rod of $N_l$ cells with heat capacity $C$
($dQ = C\,dT$):

$$
\dot Q_0 = H - k(T_0 - T_1) - k_\text{in}(T_0 - T_D),\qquad
\dot Q_i = k\,(T_{i-1} - 2T_i + T_{i+1}),
$$

$$
\dot Q_{N_l-1} = k\,(T_{N_l-2} - T_{N_l-1}) - A\,T_{N_l-1}^4,\qquad
\dot Q_{n_c} \mathrel{+}= k_\text{out}(T_D - T_{n_c}) .
$$

The dark sector absorbs heat at the core and returns it at its edge cell
$n_c$:

$$
\dot E_D = k_\text{in}(T_0 - T_D) - k_\text{out}(T_D - T_{n_c}),\qquad
n_c = \Big\lfloor \frac{E_D}{T_c^4}\Big\rfloor - 1,\qquad
T_D^4 = \frac{E_D}{n_c + 1}.
$$

Keeping $T_D$ at or below the critical temperature $T_c$ forces the dark
region (the phase boundary) to grow as energy flows in. The rod starts from
the analytic steady state of the Sun without the dark sector (linear profile
with $T_\text{surface} = (H/A)^{1/4}$), and the scheme is integrated with
explicit Euler steps.
