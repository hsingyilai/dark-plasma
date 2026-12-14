"""
Two-fluid hydrostatic equilibrium of a dark plasma in the Sun: shooting method
(forward Euler) with a 2-D parameter scan.

Two species with opposite dark magnetic charge (heavy "h" and light "l") are
trapped in the Sun's gravitational potential. In steady state each one obeys

    dn_j/dz = n_j / z^2 * ( -m_j M_enc(z) +/- g_D^2 Q_enc(z) ),
    Q_enc(z) = int_0^z (n_h - n_l) z'^2 dz'          (+ for h, - for l)

with z = r / R_sun and dimensionless n, m (see docs/model.md). The central
densities n_h(0), n_l(0) are unknown; they are fixed by requiring each species
to integrate to N particles. This script:

  1. solves the decoupled g_D = 0 limits, which bound the search region;
  2. checks whether those limits already satisfy the constraint (dark magnetic
     force negligible);
  3. otherwise scans a log-spaced grid in (n_l(0), n_l(0)/n_h(0)) and keeps the
     pair with the smallest particle-number error. Trajectories whose density
     turns upward ("explodes") are penalised by how early they fail.

Plots the error map and the best profiles against the g_D = 0 profiles.
"""

import numpy as np
import matplotlib.pyplot as plt


'''physical parameters to adjust'''
mh_phy = 10                  # GeV
ml_phy = 0.001            # GeV
gD = 0.00000034                   # dark magnetic coupling
N = 10**30                   # number of trapped dark north pole = number of trapped dark south pole


'''computational parameters to adjust'''
Nstep = 100
dz = 2 / Nstep
Nscan = 10
max_error = 0.05    # maximum allowed error


'''parameters about the sun'''
Rsun = 3.5 * 10**24          # GeV^-1
T = 1.3 * 10**(-6)           # GeV
G = 6.8 * 10**(-39)          # GeV^-2


'''normalize the physical parameters'''
mh = mh_phy / T
ml = ml_phy / T


'''package parameters together'''
parameters = [gD, N, Nstep, dz, Nscan, mh, ml]


# function used for enclosed mass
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


def n_limit(m, parameters):

    N = parameters[1]
    Nstep = parameters[2]
    dz = parameters[3]

    nh_test = np.zeros(Nstep + 1)
    nh_test[0] = 1
    nh_test[1] = 1      #dn/dr = 0 at z=0

    z = np.linspace(0, 2, Nstep + 1)

    '''the rest of the steps'''
    for i in range(1, Nstep):
        dndr = nh_test[i] / z[i]**2 * (-m * Menc(z[i]))
        nh_test[i + 1] = nh_test[i] + dndr * dz

    N_test = 0
    for i in range(1, Nstep):
        N_test += nh_test[i + 1] * z[i + 1]**2 * dz

    N_test = N_test * 5.8 * 10**19

    return N / N_test


def error(nh0, nl0, parameters):

    if nh0 < nl0:
        return 10
    else:
        gD = parameters[0]
        mh = parameters[5]
        ml = parameters[6]
        dz = parameters[3]
        N = parameters[1]
        Nstep = parameters[2]

        nh = np.zeros(Nstep + 1)
        nl = np.zeros(Nstep + 1)

        z = np.linspace(0, 2, Nstep + 1)

        nh[0] = nh0
        nh[1] = nh0  # dn/dr = 0 at z=0

        nl[0] = nl0
        nl[1] = nl0  # dn/dr = 0 at z=0

        Qenc = (nh[1] - nl[1]) * z[1] ** 2 * dz  # enclosed charge devided by 4 pi

        Flag_h = True  # to monitor if anything goes wrong
        Flag_l = True

        z_explode = 2    # the z that the result explode

        for i in range(1, Nstep):
            if Flag_h and Flag_l:
                dnhdr = nh[i] / z[i] ** 2 * (-mh * Menc(z[i]) + gD ** 2 * Qenc)
                dnldr = nl[i] / z[i] ** 2 * (-ml * Menc(z[i]) - gD ** 2 * Qenc)
                nh[i + 1] = nh[i] + dnhdr * dz
                nl[i + 1] = nl[i] + dnldr * dz

                Qenc += (nh[i + 1] - nl[i + 1]) * z[i + 1] ** 2 * dz

                if dnhdr > 0:
                    Flag_h = False
                    z_explode = z[i]

                if dnldr > 0:
                    Flag_l = False
                    z_explode = z[i]

        N_h = 0
        N_l = 0

        if Flag_h and Flag_l:
            for i in range(1, Nstep):
                N_h += nh[i + 1] * z[i + 1] ** 2 * dz
                N_l += nl[i + 1] * z[i + 1] ** 2 * dz

        N_h = N_h * 5.8 * 10 ** 19
        N_l = N_l * 5.8 * 10 ** 19

        Error = np.sqrt(((N_h - N) ** 2 + (N_l - N) ** 2) / 2 / N ** 2) + (2 - z_explode) * 9 / 2

        return Error


# for scanning the n space and find the smallest pair
def smallest_error(n_min, n_max, n_ratio_min, n_ratio_max, parameters):
    Nscan = parameters[4]

    '''scan pairs of nl(z=0) and n_ratio, see the resulting error'''
    n_ratio = np.logspace(np.log10(n_ratio_min), np.log10(n_ratio_max), Nscan)

    Error_data = np.zeros((Nscan, Nscan))     #(nl(z=0),ratio)

    for j in range(Nscan):
        nl_start = np.logspace(np.log10(n_min), np.log10(n_max * n_ratio[j]), Nscan)
        for i in range(Nscan):
            nl = nl_start[i]
            nh = nl / n_ratio[j]
            Error_data[i, j] = error(nh, nl, parameters)

    '''find the pair with smallest error'''
    i_min = 0
    j_min = 0
    Error_min = Error_data[i_min, j_min]
    for i in range(Nscan):
        for j in range(Nscan):
            if Error_data[i, j] < Error_min:
                Error_min = Error_data[i, j]
                i_min = i
                j_min = j

    smallest_set2 = [n_ratio, n_min, n_max, i_min, j_min, Error_data]
    return smallest_set2


'''compute n(z=0) for two extreme cases'''
n_max = n_limit(mh, parameters)
n_min = n_limit(ml, parameters)
error_ratio_is_min = error(n_max, n_min, parameters)     # the error of n_ratio = 1


'''check if dark magnetic force matter'''
if error_ratio_is_min < max_error:
    print("dark magnetic force doesn't matter, error = ", error_ratio_is_min)
    nl0 = n_min
    nh0 = n_max

else:
    '''scan for the smallest error'''
    n_ratio_first = np.logspace(np.log10(n_min / n_max), 0, Nscan + 1)
    n_ratio_min = n_ratio_first[1]

    smallest_set = smallest_error(n_min, n_max, n_ratio_min, 1, parameters)

    Error_data = smallest_set[5]
    i_min = smallest_set[3]
    j_min = smallest_set[4]
    n_ratio = smallest_set[0]
    n_min2 = smallest_set[1]
    n_max2 = smallest_set[2]

    print("error = ", Error_data[i_min, j_min])
    nl_start = np.logspace(np.log10(n_min2), np.log10(n_max2 * n_ratio[j_min]), Nscan)
    nl0 = nl_start[i_min]
    nh0 = nl0 / n_ratio[j_min]


'''plot the n with smallest error'''
nh = np.zeros(Nstep + 1)
nl = np.zeros(Nstep + 1)
z = np.linspace(0, 2, Nstep + 1)

nh[0] = nh0
nl[0] = nl0

nh[1] = nh0  # dn/dr = 0 at z=0
nl[1] = nl0

Qenc = (nh[1] - nl[1]) * z[1] ** 2 * dz  # enclosed charge devided by 4 pi

Flag_h = True  # to monitor if anything goes wrong
Flag_l = True

for i in range(1, Nstep):
    if Flag_h and Flag_l:
        dnhdr = nh[i] / z[i] ** 2 * (-mh * Menc(z[i]) + gD ** 2 * Qenc)
        dnldr = nl[i] / z[i] ** 2 * (-ml * Menc(z[i]) - gD ** 2 * Qenc)
        nh[i + 1] = nh[i] + dnhdr * dz
        nl[i + 1] = nl[i] + dnldr * dz

        Qenc += (nh[i + 1] - nl[i + 1]) * z[i + 1] ** 2 * dz

        if dnhdr > 0:
            Flag_h = False

        if dnldr > 0:
            Flag_l = False


'''plot the n in gD=0 limit'''

nh_weak = np.zeros(Nstep + 1)
nl_weak = np.zeros(Nstep + 1)

nh_weak[0] = n_max
nh_weak[1] = n_max  # dn/dr = 0 at z=0

nl_weak[0] = n_min
nl_weak[1] = n_min  # dn/dr = 0 at z=0

Flag_h = True  # to monitor if anything goes wrong
Flag_l = True

for i in range(1, Nstep):
    if Flag_h and Flag_l:
        dnhdr = nh_weak[i] / z[i] ** 2 * (-mh * Menc(z[i]))
        dnldr = nl_weak[i] / z[i] ** 2 * (-ml * Menc(z[i]))
        nh_weak[i + 1] = nh_weak[i] + dnhdr * dz
        nl_weak[i + 1] = nl_weak[i] + dnldr * dz

        if dnhdr > 0:
            Flag_h = False

        if dnldr > 0:
            Flag_l = False


'''plot the graphs'''
if error_ratio_is_min > max_error:

    fig, ax = plt.subplots(1,2)

    pc = ax[0].pcolor(Error_data, norm='log')
    ax[0].set(xlabel='# of nl/nh in N_scan')
    ax[0].set(ylabel='# of nl(z=0) in N_scan')
    cb = fig.colorbar(pc)
    cb.ax.set_title('error')

    ax[1].semilogy(z, nh, '-r', label="n_h")
    ax[1].semilogy(z, nh_weak, ':r', label="n_h, gD=0")
    ax[1].semilogy(z, nl, '-b', label="n_l")
    ax[1].semilogy(z, nl_weak, ':b', label="n_l, gD=0")
    ax[1].set(xlabel='r/R_sun', ylabel='R_sun^2 n/T_core')
    ax[1].legend()
else:
    fig, ax = plt.subplots()

    ax.semilogy(z, nh, '-r', label="n_h")
    ax.semilogy(z, nh_weak, ':r', label="n_h, gD=0")
    ax.semilogy(z, nl, '-b', label="n_l")
    ax.semilogy(z, nl_weak, ':b', label="n_l, gD=0")
    ax.set(xlabel='r/R_sun', ylabel='R_sun^2 n/T_core')
    ax.legend()

plt.show()

