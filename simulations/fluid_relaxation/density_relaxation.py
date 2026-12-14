"""
Time-dependent two-fluid relaxation (explicit finite differences, animated).

Instead of solving the steady-state equations directly, evolve the 1-D
spherically symmetric continuity and momentum (Euler) equations of both
species,

    dn_j/dt = -n_j dv_j/dr - v_j dn_j/dr
    dv_j/dt = -v_j dv_j/dr - (T/m_j)(1/n_j) dn_j/dr - dPhi/dr
              +/- (g_D^2/m_j) (dark magnetic force from the enclosed charge)
              - b v_j                        (artificial drag, "damping by hand")

starting from the g_D = 0 hydrostatic profiles, so the system can relax
towards its self-consistent equilibrium. Boundary conditions: zero gradient at
the centre; the outer cell is set from the gravitational density gradient. The density profiles are
collected into a matplotlib animation.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

'''physical parameters to adjust'''
mh_phy = 1                  # GeV
ml_phy = 0.001               # GeV
gD = 0                # dark magnetic coupling
N = 10**30                  # number of trapped dark north pole = number of trapped dark south pole


'''computational parameters to adjust'''
N_grid = 200              # amount of points we split r into
N_step = 500              # amount of time step
dt = 0.005
b = 0.01                   # drag force coeifficient


'''parameters about the sun'''
T = 1.3 * 10**(-6)           # GeV


'''normalize the physical parameters'''
mh = mh_phy / T
ml = ml_phy / T


# for enclosed mass
def f(a, z):
    return (2 - np.exp(-a * z) * (2 + a * z * (2 + a * z))) / a**3


# enclosed mass times G/Rsun
def Menc(z):
    a1 = 10.14
    rho0 = 0.001024                       # times 4 pi G Rsun^
    Menc1 = rho0 * f(a1, 1)               # times G/Rsun
    if z <= 1:
        M = rho0 * f(a1, z)
    else:
        M = Menc1

    return M


def n_gD_is_zero(m, N, N_grid):
    dz = 2 / (N_grid - 1)
    n_test = np.zeros(N_grid)
    n_test[0] = 1
    n_test[1] = 1      #dn/dr = 0 at r=0

    z = np.linspace(0, 2, N_grid)

    '''the rest of the steps'''
    for i in range(1, N_grid - 1):
        dndr = n_test[i] / z[i]**2 * (-m * Menc(z[i]))
        n_test[i + 1] = n_test[i] + dndr * dz

    N_test = 0
    for i in range(1, N_grid - 1):
        N_test += n_test[i + 1] * z[i + 1]**2 * dz

    N_test = N_test * 5.8 * 10**19

    return N / N_test * n_test


def Qenc(nh_data, nl_data, i_data, N_grid):
    dz = 2 / (N_grid - 1)
    z = np.linspace(0, 2, N_grid)
    Q = 0
    for i in range(1, i_data):
        Q += (nh_data[i] - nl_data[j]) * z[i]**2 * dz

    return Q


'''for animation'''
fig, ax = plt.subplots()

ax.set_xlim([0, 2])
ax.set_ylim([10**9, 10**13])
artists = []

'''run the simulation'''
dr = 2 / N_grid
r = np.linspace(0, 2, N_grid)

nh = n_gD_is_zero(ml, N, N_grid)
nl = n_gD_is_zero(mh, N, N_grid)

vh = np.zeros(N_grid)
vl = np.zeros(N_grid)

next_frame = ax.semilogy(r, nh, 'r-') + ax.semilogy(r, nl, 'b-')
artists.append(next_frame)


for i in range(N_step):
    for j in range(1, N_grid - 1):  #update every point except the first and last one

        FQ = gD**2 * Qenc(nh, nl, j, N_grid)
        aG = Menc(r[j]) / r[j]**2

        dn_hdr = (nh[j + 1] - nh[j]) / dr
        dn_ldr = (nl[j + 1] - nl[j]) / dr
        dv_hdr = (vh[j + 1] - vh[j]) / dr
        dv_ldr = (vl[j + 1] - vl[j]) / dr

        dn_hdt = - nh[j] * dv_hdr - vh[j] * dn_hdr
        dn_ldt = - nl[j] * dv_ldr - vl[j] * dn_ldr

        dv_hdt = - vh[j] * dv_hdr - dn_hdr / nh[j] / mh - aG + FQ / mh - b * vh[j]
        dv_ldt = - vl[j] * dv_ldr - dn_ldr / nl[j] / ml - aG - FQ / ml - b * vl[j]

        nh[j] += dn_hdt * dt
        nl[j] += dn_ldt * dt

        vh[j] += dv_hdt * dt
        vl[j] += dv_ldt * dt


    #update the first one
    nh[0] = nh[1]
    nl[0] = nl[1]

    nh[N_grid - 1] = nh[N_grid - 2] + Menc(2) / 2**2 * mh * nh[N_grid - 1] * dr
    nl[N_grid - 1] = nl[N_grid - 2] + Menc(2) / 2**2 * ml * nl[N_grid - 1] * dr

    next_frame = ax.semilogy(r, nh, 'r-') + ax.semilogy(r, nl, 'b-')
    artists.append(next_frame)






ani = animation.ArtistAnimation(fig=fig, artists=artists, interval=50)

plt.show()

