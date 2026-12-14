"""
Toy model of heat transport from the solar core into a dark sector with a
growing phase boundary (explicit finite differences, animated).

The Sun is a 1-D rod of Nl cells with constant heat capacity C_sun:
  * constant heating H injected in the first (core) cell;
  * nearest-neighbour conduction k_sun (discrete heat equation);
  * Stefan-Boltzmann loss -A_sun T^4 from the last (surface) cell;
  * initial state: the analytic steady state of the bare rod.

A dark sector draws heat from the core (k_in) and returns it to the solar cell
at its outer edge (k_out). Its thermal energy E_D = (n_c + 1) T_D^4 is shared by
the n_c + 1 cells it occupies, and the region grows whenever T_D would exceed
the critical temperature T_c (n_c = floor(E_D / T_c^4) - 1): the phase boundary
moves outward as heat flows in.

The animation shows the solar temperature (bottom row) and the dark-sector
temperature (top row) as the boundary grows.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import Normalize

Nl = 100
Nstep = 1000000
dt = 0.000001

Nani = 400
NTD = 1

H = 0.001
ksun = 1
Csun = 0.00001
Asun = 1000000

kin = 0.00001
kout = 1

Tend = (H / Asun)**0.25
Tcore = (Nl - 1) * H / ksun + Tend
Tsun = np.linspace(Tcore, Tend, Nl)
T_ani = np.zeros([Nani, 2, Nl])
T_ani[0, 0, :] = Tsun

nc = int(Nl / 10) - 1
Tc = Tcore * 0.4
TD = Tc
ED = (nc + 1) * TD**4
T_ani[0, 1, 0:nc + 1] = TD * NTD

x = np.linspace(0, 1, Nl)
y = np.linspace(0, 2, 2)
X, Y = np.meshgrid(x, y)

take = False
i_ani = 0
for i in range(1, Nstep):
    dQ = np.zeros(Nl)
    dQ[0] = H * dt - ksun * (Tsun[0] - Tsun[1]) * dt - kin * (Tsun[0] - TD) * dt
    for j in range(1, Nl - 1):
        dQ[j] = ksun * (Tsun[j - 1] - 2 * Tsun[j] + Tsun[j + 1]) * dt  # heat conduction
    dQ[Nl - 1] = ksun * (Tsun[Nl - 2] - Tsun[Nl - 1]) * dt - Asun * Tsun[Nl - 1]**4 * dt
    dQ[nc] += kout * (TD - Tsun[nc]) * dt

    ED += kin * (Tsun[0] - TD) * dt - kout * (TD - Tsun[nc]) * dt
    nc = int(ED / Tc**4) - 1
    TD = (ED / (nc + 1))**0.25

    if nc > Nl - 1:
        nc = Nl - 1

    for j in range(Nl):
        Tsun[j] += dQ[j] / Csun

    if i > (i_ani + 1) * Nstep / Nani - 1:
        i_ani += 1
        take = True

    if take:
        T_ani[i_ani, 0, :] = Tsun
        T_ani[i_ani, 1, 0: nc + 1] = TD * NTD
        take = False


fig, ax = plt.subplots()
vmin, vmax = np.min(T_ani), np.max(T_ani)
vmin = float(vmin)
vmax = float(vmax)
pcm = ax.pcolormesh(X, Y, T_ani[0, :, :], cmap='viridis', norm=Normalize(vmin=vmin, vmax=vmax))
fig.colorbar(pcm, ax=ax)


def update(i_up):
    new_data = T_ani[i_up, :, :]
    pcm.set_array(new_data.ravel())

    return pcm, ax.title


ani = animation.FuncAnimation(
    fig,  # The figure object
    update,  # The function to call each frame
    frames=Nani,  # Total number of frames
    interval=30,  # Delay between frames in milliseconds
    repeat=True  # Loop the animation
)

# 5. Display or save the animation
plt.show()
