"""
Zoomed divergence map with error overlay that also marks and prints the
central densities (n_l(0), n_h(0)) with the smallest particle-number error.
Feed the printed values to 5_plot_solution.py.
"""

import numpy as np
import matplotlib.pyplot as plt


'''physical parameters to adjust'''
mh_phy = 1                 # GeV
ml_phy = 0.01               # GeV
N = 10**30.03                 # number of trapped mh = number of trapped ml
gD = 3 * 10**(-5)                 # dark magnetic coupling

'''computational parameter to adjust'''
N_grid = 1000
N_scan = 10

nl_lower = 10**10.91824
nl_upper = 10**10.91826
nh_lower = 10**11.49344
nh_upper = 10**11.49364


'''parameters about the sun'''
T = 1.3 * 10**(-6)           # GeV


'''normalize the physical parameters'''
mh = mh_phy / T
ml = ml_phy / T


# approximate density of the sun times 4 pi G R_sun^2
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


# calculate the distribution when g_D=0, n Rsun^2 / T_core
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
def n_l_and_n_h(nstart_, ml_, mh_, g, n_grid, n_upper, n_lower):
    nl_ = np.zeros(n_grid)
    nh_ = np.zeros(n_grid)

    r_ = np.linspace(0, 2, n_grid)

    nl_[0] = nstart_[0]
    nh_[0] = nstart_[1]

    ul = 0
    uh = 0

    n_vec = [nl_[0], nh_[0], ul, uh]

    case = 0
    for i_ in range(n_grid - 1):
        if case == 0:
            n_vec = rk_update(n_vec, ml_, mh_, g, r_[i_], n_grid)
            nl_[i_ + 1] = n_vec[0]
            nh_[i_ + 1] = n_vec[1]

            if nl_[i_ + 1] < n_lower:
                case = 1
            if nh_[i_ + 1] < n_lower:
                case = 2
            if nl_[i_ + 1] > n_upper:
                case = 3
            if nh_[i_ + 1] > n_upper:
                case = 4
        else:
            nl_[i_ + 1] = nl_[i_]
            nh_[i_ + 1] = nh_[i_]

    nlh_ = [nl_, nh_, case]

    return nlh_


# calculate the error of given distribution
def error_of_nlh(nlh_, number, n_grid):
    nl_ = nlh_[0]
    nh_ = nlh_[1]
    numberl = intnumber(nl_, n_grid)
    numberh = intnumber(nh_, n_grid)

    error_ = np.sqrt(((numberl - number)**2 + (numberh - number)**2) / 2 / number**2)

    return error_


'''run the g_D=0 case'''
nl0 = n_g_is_0(ml, N, N_grid)
nh0 = n_g_is_0(mh, N, N_grid)

'''scan the other nstart'''
nl_scan = np.logspace(np.log10(nl_lower), np.log10(nl_upper), N_scan)
nh_scan = np.logspace(np.log10(nh_lower), np.log10(nh_upper), N_scan)

scan_data = np.zeros([N_scan, N_scan])  # (y, x)

min_error = 1
i_min = 0
j_min = 0

for i in range(N_scan):
    print("i =", i)
    for j in range(N_scan):
        if nl_scan[i] < nh_scan[j]:
            nstart = [nl_scan[i], nh_scan[j]]
            nlh = n_l_and_n_h(nstart, ml, mh, gD, N_grid, nh0[0], nh0[N_grid - 1])
            if nlh[2] == 0:
                error = error_of_nlh(nlh, N, N_grid)
                scan_data[j, i] = 100 * error
                if error < min_error:
                    min_error = error
                    i_min = i
                    j_min = j
            else:
                scan_data[j, i] = nlh[2]
        else:
            scan_data[j, i] = 5

print("best nstart(nl, nh) =", [nl_scan[i_min], nh_scan[j_min]])
print("error =", min_error)


fig, ax = plt.subplots()

plt.plot(np.log10(nl_scan[i_min]), np.log10(nh_scan[j_min]), 'o')
pc = ax.pcolormesh(np.log10(nl_scan), np.log10(nh_scan), scan_data, cmap='gist_rainbow')  # (x, y, z)
cb = fig.colorbar(pc)
ax.set(xlabel="log_10(n_l)", ylabel="log_10(n_h)")
ax.set(title="N=10^" + str(np.log10(N * 1.0)) + ", gD=" + str(gD) + ", ml=" + str(ml_phy) + "(GeV), mh=" + str(mh_phy) + "(GeV)")

plt.show()
