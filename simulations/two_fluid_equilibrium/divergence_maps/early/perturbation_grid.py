"""
First look at how the shooting solution blows up.

Integrates a candidate solution and its 8 neighbours (each central density
multiplied or divided by `factor`) and plots them on a 3 x 3 grid, together
with the g_D = 0 profiles. Earlier version of the divergence-map workflow.
"""

import numpy as np
import matplotlib.pyplot as plt


'''physical parameters to adjust'''
mh_phy = 1                 # GeV
ml_phy = 0.01               # GeV
N = 10**34                 # number of trapped mh = number of trapped ml
gD = 1.7782794100389245 * 10**(-7)                 #dark magnetic coupling
nstart0 = [475627401823308.1, 5458243122633410.0]

'''computational parameter to adjust'''
N_grid = 1000
factor = 1.02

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

            if nh_[i_ + 1] > n_upper:
                case = 1

            if nh_[i_ + 1] < n_lower:
                case = 2

            if nl_[i_ + 1] > n_upper:
                case = 3

            if nl_[i_ + 1] < n_lower:
                case = 4

        else:
            nl_[i_ + 1] = nl_[i_]
            nh_[i_ + 1] = nh_[i_]

    nlh_ = [nl_, nh_, case]

    return nlh_


# calculate the error of given distribution
def error_of_nlh(nlh_, number, n_grid):
    if nlh_[2]:
        nl_ = nlh_[0]
        nh_ = nlh_[1]
        numberl = intnumber(nl_, n_grid)
        numberh = intnumber(nh_, n_grid)

        error_ = np.sqrt(((numberl - number)**2 + (numberh - number)**2) / 2 / number**2)
    else:
        error_ = 10

    return error_


# temperature in GeV
def temperature(z):
    tem0 = 1.3 * 10**(-6)
    b1 = 2.821
    b2 = 33.13
    b3 = 5.4
    a4 = 1.003
    tem1 = tem0 * np.exp(-b1 * 0.84)
    tem2 = tem1 * np.exp(-b2 * 0.16)
    tem3 = tem2 * (2.5)**b3

    if z <= 0.84:

        tem = tem0 * np.exp(-b1 * z)

    elif z <= 1:

        tem = tem1 * np.exp(-b2 * (z - 0.84))

    elif z <= 1.005:

        tem = tem2

    elif z <= 1.008:

        tem = tem2 * ((z - a4) / (1.005 - a4))**b3

    else:

        tem = tem3

    return tem


# electron density in GeV^3
def ne(r_):
    return rhosun(r_) * 1.05 * 10**(-12)


# plasma frequency square in GeV^2
def wp_square(r_):
    return 24591.7 * ne(r_) / 137


# Lambda_C
def lambda_c(r_):
    return np.sqrt(3.23 * 10**7 * temperature(r_)**3 / ne(r_))


# electron-ion collision rate in GeV
def nu(r_):
    return 0.00787729 * ne(r_) / np.sqrt(temperature(r_)**3) * np.log10(lambda_c(r_))


# compute epsilon
def epsilon(nl, g, ml_physical, n_grid):
    z = np.linspace(0, 2, n_grid)
    dz = 2 / (n_grid - 1)
    integral = 0
    for i_ in range(n_grid):
        if z[i_] > 1:
            integral += nl[i_] * nu(z[i_]) / wp_square(z[i_]) * z[i_]**2 * dz

    return np.sqrt(10**11 * ml_physical / g**2 / integral)


'''run the g_D=0 and stable nstart'''
nl0 = n_g_is_0(ml, N, N_grid)
nh0 = n_g_is_0(mh, N, N_grid)

nlh0 = n_l_and_n_h(nstart0, ml, mh, gD, N_grid, nh0[0], nh0[N_grid - 1])

'''run the other nstart'''
nstart1 = [nstart0[0] / factor, nstart0[1] / factor]
nstart2 = [nstart0[0], nstart0[1] / factor]
nstart3 = [nstart0[0] * factor, nstart0[1] / factor]
nstart4 = [nstart0[0] / factor, nstart0[1]]
nstart5 = [nstart0[0] * factor, nstart0[1]]
nstart6 = [nstart0[0] / factor, nstart0[1] * factor]
nstart7 = [nstart0[0], nstart0[1] * factor]
nstart8 = [nstart0[0] * factor, nstart0[1] * factor]

nlh1 = n_l_and_n_h(nstart1, ml, mh, gD, N_grid, nh0[0], nh0[N_grid - 1])
nlh2 = n_l_and_n_h(nstart2, ml, mh, gD, N_grid, nh0[0], nh0[N_grid - 1])
nlh3 = n_l_and_n_h(nstart3, ml, mh, gD, N_grid, nh0[0], nh0[N_grid - 1])
nlh4 = n_l_and_n_h(nstart4, ml, mh, gD, N_grid, nh0[0], nh0[N_grid - 1])
nlh5 = n_l_and_n_h(nstart5, ml, mh, gD, N_grid, nh0[0], nh0[N_grid - 1])
nlh6 = n_l_and_n_h(nstart6, ml, mh, gD, N_grid, nh0[0], nh0[N_grid - 1])
nlh7 = n_l_and_n_h(nstart7, ml, mh, gD, N_grid, nh0[0], nh0[N_grid - 1])
nlh8 = n_l_and_n_h(nstart8, ml, mh, gD, N_grid, nh0[0], nh0[N_grid - 1])


fig, ax = plt.subplots(3, 3)

'''
00 01 02
10 11 12
20 21 22
'''

r = np.linspace(0, 2, N_grid)

ax[1, 1].semilogy(r, nl0, '--b')
ax[1, 1].semilogy(r, nh0, '--r')
ax[1, 1].semilogy(r, nlh0[0], '-b')
ax[1, 1].semilogy(r, nlh0[1], '-r')

ax[2, 0].semilogy(r, nl0, '--b')
ax[2, 0].semilogy(r, nh0, '--r')
ax[2, 0].semilogy(r, nlh1[0], '-b')
ax[2, 0].semilogy(r, nlh1[1], '-r')

ax[2, 1].semilogy(r, nl0, '--b')
ax[2, 1].semilogy(r, nh0, '--r')
ax[2, 1].semilogy(r, nlh2[0], '-b')
ax[2, 1].semilogy(r, nlh2[1], '-r')

ax[2, 2].semilogy(r, nl0, '--b')
ax[2, 2].semilogy(r, nh0, '--r')
ax[2, 2].semilogy(r, nlh3[0], '-b')
ax[2, 2].semilogy(r, nlh3[1], '-r')

ax[1, 0].semilogy(r, nl0, '--b')
ax[1, 0].semilogy(r, nh0, '--r')
ax[1, 0].semilogy(r, nlh4[0], '-b')
ax[1, 0].semilogy(r, nlh4[1], '-r')

ax[1, 2].semilogy(r, nl0, '--b')
ax[1, 2].semilogy(r, nh0, '--r')
ax[1, 2].semilogy(r, nlh5[0], '-b')
ax[1, 2].semilogy(r, nlh5[1], '-r')

ax[0, 0].semilogy(r, nl0, '--b')
ax[0, 0].semilogy(r, nh0, '--r')
ax[0, 0].semilogy(r, nlh6[0], '-b')
ax[0, 0].semilogy(r, nlh6[1], '-r')

ax[0, 1].semilogy(r, nl0, '--b')
ax[0, 1].semilogy(r, nh0, '--r')
ax[0, 1].semilogy(r, nlh7[0], '-b')
ax[0, 1].semilogy(r, nlh7[1], '-r')

ax[0, 2].semilogy(r, nl0, '--b')
ax[0, 2].semilogy(r, nh0, '--r')
ax[0, 2].semilogy(r, nlh8[0], '-b')
ax[0, 2].semilogy(r, nlh8[1], '-r')

ax[2, 1].set(xlabel='r/R_sun')
ax[1, 0].set(ylabel='R_sun^2 n/R_core')
ax[0, 1].set(title="factor =" + str(factor))

plt.show()
