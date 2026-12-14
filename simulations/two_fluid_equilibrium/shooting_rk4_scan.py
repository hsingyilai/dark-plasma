"""
Two-fluid hydrostatic equilibrium: shooting method with 4th-order Runge-Kutta.

Same physical problem as shooting_euler_scan.py, but integrated as a coupled
2nd-order system for (n_l, n_h) with a piecewise-exponential fit of the solar
density profile (core -> convective zone -> photosphere -> corona):

    n_j'' = -m_j n_j rho_sun(z) + (n_j'/n_j - 2/z) n_j' +/- g_D^2 n_j (n_h - n_l),
    n_j'(0) = 0.

The g_D = 0 profiles are normalised to N particles and give the starting point
of a 2-D scan over (n_l(0), n_h(0)); if the best point is good enough, the scan
is repeated on a zoomed-in window around it. Integrations that rise above their
starting value are flagged as unphysical.
"""

import numpy as np
import matplotlib.pyplot as plt


'''physical parameters to adjust'''
mh_phy = 1                 # GeV
ml_phy = 0.1               # GeV
gD = 0.001                 # dark magnetic coupling
N = 10**25                   # number of trapped mh = number of trapped ml


'''computational parameter to adjust'''
N_grid = 1000
N_scan = 10
max_error = 0.1


'''parameters about the sun'''
T = 1.3 * 10**(-6)           # GeV


'''normalize the physical parameters'''
mh = mh_phy / T
ml = ml_phy / T


# approximate density of the sun
def rhosun(r_):
    rho0 = 0.00102
    a1 = 10.14
    a2 = 138.2
    a3 = 3177
    r1 = 0.92
    r2 = 1.006
    r3 = 1.003
    rho1 = rho0 * np.exp(- a1 * r1)
    rho2 = rho1 * np.exp(- a2 * (1 - r1))
    rho3 = rho2 * np.exp(- a3 * (r2 - 1))
    if r_ <= r1:
        rho_ = rho0 * np.exp(- a1 * r_)
    elif r_ <= 1:
        rho_ = rho1 * np.exp(- a2 * (r_ - r1))
    elif r_ <= r2:
        rho_ = rho2 * np.exp(- a3 * (r_ - 1))
    else:
        rho_ = rho3 * (r2 - r3) / (r_ - r3)

    return rho_


# for Runge-Kutta
def y(nl_, nh_, uh_, mh_, g_, r_):
    y1 = - mh_ * nh_ * rhosun(r_)

    if r_ == 0:
        y2 = 0
    else:
        y2 = (uh_ / nh_ - 2 / r_) * uh_

    y3 = g_**2 * nh_ * (nh_ - nl_)

    return y1 + y2 + y3


# update density with Runge-Kutta
def rk_update(n_vec_, ml_, mh_, g_, r_, n_grid_):
    dr = 2 / (n_grid_ - 1)
    nl_ = n_vec_[0]
    nh_ = n_vec_[1]
    ul_ = n_vec_[2]
    uh_ = n_vec_[3]

    knl1 = ul_
    knh1 = uh_
    kul1 = y(nh_, nl_, ul_, ml_, g_, r_)
    kuh1 = y(nl_, nh_, uh_, mh_, g_, r_)

    knl2 = ul_ + kul1 * dr / 2
    knh2 = uh_ + kuh1 * dr / 2
    kul2 = y(nh_ + knh1 * dr / 2, nl_ + knl1 * dr / 2, ul_ + kul1 * dr / 2, ml_, g_, r_ + dr / 2)
    kuh2 = y(nl_ + knl1 * dr / 2, nh_ + knh1 * dr / 2, uh_ + kuh1 * dr / 2, mh_, g_, r_ + dr / 2)

    knl3 = ul_ + kul2 * dr / 2
    knh3 = uh_ + kuh2 * dr / 2
    kul3 = y(nh_ + knh2 * dr / 2, nl_ + knl2 * dr / 2, ul_ + kul2 * dr / 2, ml_, g_, r_ + dr / 2)
    kuh3 = y(nl_ + knl2 * dr / 2, nh_ + knh2 * dr / 2, uh_ + kuh2 * dr / 2, mh_, g_, r_ + dr / 2)

    knl4 = ul_ + kul3 * dr
    knh4 = uh_ + kuh3 * dr
    kul4 = y(nh_ + knh3 * dr, nl_ + knl3 * dr, ul_ + kul3 * dr, ml_, g_, r_ + dr)
    kuh4 = y(nl_ + knh3 * dr, nh_ + knh3 * dr, uh_ + kuh3 * dr, mh_, g_, r_ + dr)

    nl_2 = nl_ + (knl1 + 2 * knl2 + 2 * knl3 + knl4) / 6 * dr
    nh_2 = nh_ + (knh1 + 2 * knh2 + 2 * knh3 + knh4) / 6 * dr
    ul_2 = ul_ + (kul1 + 2 * kul2 + 2 * kul3 + kul4) / 6 * dr
    uh_2 = uh_ + (kuh1 + 2 * kuh2 + 2 * kuh3 + kuh4) / 6 * dr

    n_vec_2_ = np.zeros(4)

    n_vec_2_[0] = nl_2
    n_vec_2_[1] = nh_2
    n_vec_2_[2] = ul_2
    n_vec_2_[3] = uh_2

    return n_vec_2_


# integrate N
def intnumber(n_, n_grid_):
    z = np.linspace(0, 2, n_grid_)
    dz = 2 / (n_grid_ - 1)

    number_ = 0
    for i_ in range(n_grid_):
        number_ += z[i_]**2 * n_[i_] * dz

    return number_ * 5.8 * 10**19


# calculate the distribution when g_D=0
def n_g_is_0(m, number, n_grid):
    n0 = np.zeros(n_grid)

    n0[0] = 1

    u0 = 0                  # dn_l/dr

    r_ = np.linspace(0, 2, n_grid)

    n_vec0 = [n0[0], n0[0], u0, u0]

    for i_ in range(n_grid - 1):
        n_vec0 = rk_update(n_vec0, m, m, 0, r_[i_], n_grid)
        n0[i_ + 1] = n_vec0[0]

    n0 = n0 * number / intnumber(n0, n_grid)

    return n0


# calculate [nl, nh] with g_D non-zero
def n_l_and_n_h(nstart_, ml_, mh_, g, n_grid):
    nl_ = np.zeros(n_grid)
    nh_ = np.zeros(n_grid)

    r_ = np.linspace(0, 2, n_grid)

    nl_[0] = nstart_[0]
    nh_[0] = nstart_[1]

    ul = 0
    uh = 0

    n_vec = [nl_[0], nh_[0], ul, uh]

    flag = True      # flag for exploding
    for i_ in range(n_grid - 1):
        if flag:
            n_vec = rk_update(n_vec, ml_, mh_, g, r_[i_], n_grid)
            nl_[i_ + 1] = n_vec[0]
            nh_[i_ + 1] = n_vec[1]

            if nl_[i_] > nstart_[0] or nh_[i_] > nstart_[1]:
                flag = False
                print("g_D is too big or N_scan is too small.")

    nlh_ = [nl_, nh_, flag]

    return nlh_


def error_of_nlh(nlh_, number, n_grid):
    nl_ = nlh_[0]
    nh_ = nlh_[1]
    numberl = intnumber(nl_, n_grid)
    numberh = intnumber(nh_, n_grid)

    return np.sqrt(((numberl - number)**2 + (numberh - number)**2) / 2 / number**2)


def find_smallest(nstart1, ml_, mh_, g, number, n_scan, n_grid, max_error_):

    if nstart1[0] * 2 < nstart1[1]:
        nl_start = np.linspace(nstart1[0], nstart1[0] * 2, n_scan)
        nh_start = np.linspace(nstart1[1] / 2, nstart1[1], n_scan)
    else:
        nl_start = np.linspace(nstart1[0], nstart1[1], n_scan)
        nh_start = np.linspace(nstart1[0], nstart1[1], n_scan)

    error_scan = np.zeros([n_scan, n_scan])
    for i_ in range(n_scan):
        for j_ in range(n_scan):
            nstart_ = [nl_start[i_], nh_start[j_]]
            nlh_ = n_l_and_n_h(nstart_, ml_, mh_, g, n_grid)
            if nlh_[2]:
                error_scan[i_, j_] = error_of_nlh(nlh_, number, n_grid)
            else:
                error_scan[i_, j_] = 10

    i_min = 0
    j_min = 0
    error_ij_min = error_scan[0, 0]
    for i_ in range(n_scan):
        for j_ in range(n_scan):
            if error_scan[i_, j_] < error_ij_min:
                i_min = i_
                j_min = j_
                error_ij_min = error_scan[i_, j_]

    if error_ij_min < max_error_:
        '''zoom in and scan again'''
        nl1 = nl_start[i_min - 1]
        nh1 = nh_start[j_min - 1]

        nl2 = nl_start[i_min + 1]
        nh2 = nh_start[j_min + 1]

        nl_start = np.linspace(nl1, nl2, n_scan)
        nh_start = np.linspace(nh1, nh2, n_scan)

        error_scan = np.zeros([n_scan, n_scan])
        for i_ in range(n_scan):
            for j_ in range(n_scan):
                nstart_ = [nl_start[i_], nh_start[j_]]
                nlh_ = n_l_and_n_h(nstart_, ml_, mh_, g, n_grid)
                error_scan[i_, j_] = error_of_nlh(nlh_, number, n_grid)

        i_min = 0
        j_min = 0
        error_ij_min = error_scan[0, 0]
        for i_ in range(n_scan):
            for j_ in range(n_scan):
                if error_scan[i_, j_] < error_ij_min:
                    i_min = i_
                    j_min = j_
                    error_ij_min = error_scan[i_, j_]
    else:
        print("error too big.")

    scan_result_ = [nl_start[i_min], nh_start[j_min], i_min, j_min, error_scan, nl_start, nh_start]
    return scan_result_


'''run simulation with g_D=0 to match N'''
nl0 = n_g_is_0(ml, N, N_grid)
nh0 = n_g_is_0(mh, N, N_grid)


'''compute with g_D and find the one with smallest error.'''

nstart = [nl0[0], nh0[0]]

scan_result = find_smallest(nstart, ml, mh, gD, N, N_scan, N_grid, max_error)


'''plotting and show the result'''
nstart = [scan_result[0], scan_result[1]]
nlh = n_l_and_n_h(nstart, ml, mh, gD, N_grid)
nl = nlh[0]
nh = nlh[1]
error = scan_result[4]
i = scan_result[2]
j = scan_result[3]
nl_grid = scan_result[5]
nh_grid = scan_result[6]


print('lowest error is = ', error[i, j])


fig, ax = plt.subplots(1, 2)

r = np.linspace(0, 2, N_grid)

pc = ax[0].pcolormesh(nh_grid, nl_grid, error)
ax[0].set(xlabel='nh_start')
ax[0].set(ylabel='nl_start')
cb = fig.colorbar(pc)
cb.ax.set_title('error')

ax[1].semilogy(r, nl, '-b', label="n_l")
ax[1].semilogy(r, nh, '-r', label="n_h")
ax[1].semilogy(r, nh0, '--r', label="n_h, g_D=0")
ax[1].semilogy(r, nl0, '--b', label="n_l, g_D=0")
ax[1].set(xlabel='r/R_sun', ylabel='R_sun^2 n/R_core')
ax[1].legend()

plt.show()
