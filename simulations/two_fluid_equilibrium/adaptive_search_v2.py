"""
Two-fluid equilibrium: adaptive compass search, version 2.

Same algorithm as adaptive_search_v1.py, but the second search direction is the
central density ratio n_l(0)/n_h(0) instead of n_h(0) alone. The low-error
region is a narrow diagonal valley in the (n_l, n_h) plane (see
divergence_maps/), and steps along the ratio follow it far better than
independent steps in each density.
"""

import numpy as np
import matplotlib.pyplot as plt


'''physical parameters to adjust'''
mh_phy = 1                 # GeV
ml_phy = 0.1               # GeV
N = 10**25                 # number of trapped mh = number of trapped ml
gD_start = 0.001           # starting dark magnetic coupling


'''computational parameter to adjust'''
N_grid = 1000
N_trial = 1
max_error = 0.1
gscale = 10
nlscale = 1.4
nratioscale = 10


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

    nlh_ = [nl_, nh_, flag]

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


'''run simulation with the starting density of g_D=0'''
nl0 = n_g_is_0(ml, N, N_grid)
nh0 = n_g_is_0(mh, N, N_grid)
nstartA = [nl0[0], nh0[0]]
nlhA = n_l_and_n_h(nstartA, ml, mh, gD_start, N_grid)
if nlhA[2]:
    errorA = error_of_nlh(nlhA, N, N_grid)
else:
    while not nlhA[2]:
        gD_start = gD_start / gscale
        nlhA = n_l_and_n_h(nstartA, ml, mh, gD_start, N_grid)

    errorA = error_of_nlh(nlhA, N, N_grid)


'''check the nearby points is close enough'''
nstartB = [nstartA[0] * nlscale, nstartA[1]]
nlhB = n_l_and_n_h(nstartB, ml, mh, gD_start, N_grid)
while not nlhB[2]:
    nlscale = np.sqrt(nlscale)
    nstartB = [nstartA[0] * nlscale, nstartA[1]]
    nlhB = n_l_and_n_h(nstartB, ml, mh, gD_start, N_grid)
errorB = error_of_nlh(nlhB, N, N_grid)

while errorB > errorA:
    nlscale = np.sqrt(nlscale)
    nstartB = [nstartA[0] * nlscale, nstartA[1]]
    nlhB = n_l_and_n_h(nstartB, ml, mh, gD_start, N_grid)
    errorB = error_of_nlh(nlhB, N, N_grid)


nratio = nl0[0] / nh0[0] * nratioscale

nstartC = [nstartA[0], nstartA[0] / nratio]
nlhC = n_l_and_n_h(nstartC, ml, mh, gD_start, N_grid)
while not nlhC[2]:
    nratio = nratio / nratioscale
    nratioscale = np.sqrt(nratioscale)
    nratio = nratio * nratioscale
    nstartC = [nstartA[0], nstartA[0] / nratio]
    nlhC = n_l_and_n_h(nstartC, ml, mh, gD_start, N_grid)
errorC = error_of_nlh(nlhC, N, N_grid)

while errorC > errorA:
    nratio = nratio / nratioscale
    nratioscale = np.sqrt(nratioscale)
    nratio = nratio * nratioscale
    nstartC = [nstartA[0], nstartA[0] / nratio]
    nlhC = n_l_and_n_h(nstartC, ml, mh, gD_start, N_grid)
    errorC = error_of_nlh(nlhC, N, N_grid)

if errorB > errorC:
    nstartA = nstartC
    errorA = errorC
else:
    nstartA = nstartB
    errorA = errorB


'''decrease nscale and move until the error is small enough'''
while errorA > max_error:

    flag_smallest = False
    while not flag_smallest:
        nstartB = [nstartA[0] * nlscale, nstartA[1]]
        nstartC = [nstartA[0], nstartA[0] / nratio]
        nstartD = [nstartA[0] / nlscale, nstartA[1]]
        nstartE = [nstartA[0], nstartA[0] * nratio]
        nlhB = n_l_and_n_h(nstartB, ml, mh, gD_start, N_grid)
        nlhC = n_l_and_n_h(nstartC, ml, mh, gD_start, N_grid)
        nlhD = n_l_and_n_h(nstartD, ml, mh, gD_start, N_grid)
        nlhE = n_l_and_n_h(nstartE, ml, mh, gD_start, N_grid)
        errorB = error_of_nlh(nlhB, N, N_grid)
        errorC = error_of_nlh(nlhC, N, N_grid)
        errorD = error_of_nlh(nlhD, N, N_grid)
        errorE = error_of_nlh(nlhE, N, N_grid)

        error_array = [errorA, errorB, errorC, errorD, errorE]
        min_index = np.argmin(error_array)

        if min_index == 0:
            flag_smallest = True
        elif min_index == 1:
            errorA = errorB
            nstartA = nstartB
        elif min_index == 2:
            errorA = errorC
            nstartA = nstartC
        elif min_index == 3:
            errorA = errorD
            nstartA = nstartD
        elif min_index == 4:
            errorA = errorE
            nstartA = nstartE
        else:
            print("unknown condition occur")

    nlscale = np.sqrt(nlscale)
    nratio = nratio * nratioscale
    nratioscale = np.sqrt(nratioscale)
    nratio = nratio / nratioscale


'''increase gD'''
gD = gD_start * gscale
nlhA = n_l_and_n_h(nstartA, ml, mh, gD, N_grid)

while not nlhA[2]:
    gscale = np.sqrt(gscale)
    gD = gD_start * gscale
    nlhA = n_l_and_n_h(nstartA, ml, mh, gD, N_grid)

errorA = error_of_nlh(nlhA, N, N_grid)

'''after increasing g_D, check the nearby points is close enough'''
nstartB = [nstartA[0] * nlscale, nstartA[1]]
nlhB = n_l_and_n_h(nstartB, ml, mh, gD, N_grid)
while not nlhB[2]:
    nlscale = np.sqrt(nlscale)
    nstartB = [nstartA[0] * nlscale, nstartA[1]]
    nlhB = n_l_and_n_h(nstartB, ml, mh, gD, N_grid)

errorB = error_of_nlh(nlhB, N, N_grid)

while errorB > errorA:
    nlscale = np.sqrt(nlscale)
    nstartB = [nstartA[0] * nlscale, nstartA[1]]
    nlhB = n_l_and_n_h(nstartB, ml, mh, gD, N_grid)
    errorB = error_of_nlh(nlhB, N, N_grid)

nstartC = [nstartA[0], nstartA[0] / nratio]
nlhC = n_l_and_n_h(nstartC, ml, mh, gD, N_grid)
while not nlhC[2]:
    nratio = nratio * nratioscale
    nratioscale = np.sqrt(nratioscale)
    nratio = nratio / nratioscale
    nstartC = [nstartA[0], nstartA[0] / nratio]
    nlhC = n_l_and_n_h(nstartC, ml, mh, gD, N_grid)
errorC = error_of_nlh(nlhC, N, N_grid)

while errorC > errorA:
    nratio = nratio * nratioscale
    nratioscale = np.sqrt(nratioscale)
    nratio = nratio / nratioscale
    nstartC = [nstartA[0], nstartA[0] / nratio]
    nlhC = n_l_and_n_h(nstartC, ml, mh, gD, N_grid)
    errorC = error_of_nlh(nlhC, N, N_grid)

print("debug1")

if errorB > errorC:
    nstartA = nstartC
    errorA = errorC
else:
    nstartA = nstartB
    errorA = errorB

'''after increasing g_D, decrease nscale and move until the error is small enough'''
while errorA > max_error:

    print("error =", errorA)

    flag_smallest = False
    while not flag_smallest:
        nstartB = [nstartA[0] * nlscale, nstartA[1]]
        nstartC = [nstartA[0], nstartA[0] / nratio]
        nstartD = [nstartA[0] / nlscale, nstartA[1]]
        nstartE = [nstartA[0], nstartA[0] / nratio * nratioscale**2]
        nlhB = n_l_and_n_h(nstartB, ml, mh, gD, N_grid)
        nlhC = n_l_and_n_h(nstartC, ml, mh, gD, N_grid)
        nlhD = n_l_and_n_h(nstartD, ml, mh, gD, N_grid)
        nlhE = n_l_and_n_h(nstartE, ml, mh, gD, N_grid)
        errorB = error_of_nlh(nlhB, N, N_grid)
        errorC = error_of_nlh(nlhC, N, N_grid)
        errorD = error_of_nlh(nlhD, N, N_grid)
        errorE = error_of_nlh(nlhE, N, N_grid)

        error_array = [errorA, errorB, errorC, errorD, errorE]
        min_index = np.argmin(error_array)

        if min_index == 0:
            flag_smallest = True
        elif min_index == 1:
            errorA = errorB
            nstartA = nstartB
        elif min_index == 2:
            errorA = errorC
            nstartA = nstartC
        elif min_index == 3:
            errorA = errorD
            nstartA = nstartD
        elif min_index == 4:
            errorA = errorE
            nstartA = nstartE
        else:
            print("unknown condition occur")

    nlscale = np.sqrt(nlscale)
    nratio = nratio * nratioscale
    nratioscale = np.sqrt(nratioscale)
    nratio = nratio / nratioscale

print("debug2")

'''repeat increasing g_D'''

for i in range(N_trial):
    '''increase gD'''
    gD = gD * gscale
    nlhA = n_l_and_n_h(nstartA, ml, mh, gD, N_grid)

    while not nlhA[2]:
        gD = gD / gscale
        gscale = np.sqrt(gscale)
        gD = gD * gscale
        nlhA = n_l_and_n_h(nstartA, ml, mh, gD, N_grid)

    print("g_D =", gD)

    errorA = error_of_nlh(nlhA, N, N_grid)

    '''after increasing g_D, check the nearby points is close enough'''
    nstartB = [nstartA[0] * nlscale, nstartA[1]]
    nlhB = n_l_and_n_h(nstartB, ml, mh, gD, N_grid)
    while not nlhB[2]:
        nlscale = np.sqrt(nlscale)
        nstartB = [nstartA[0] * nlscale, nstartA[1]]
        nlhB = n_l_and_n_h(nstartB, ml, mh, gD, N_grid)

    errorB = error_of_nlh(nlhB, N, N_grid)

    while errorB > errorA:
        nlscale = np.sqrt(nlscale)
        nstartB = [nstartA[0] * nlscale, nstartA[1]]
        nlhB = n_l_and_n_h(nstartB, ml, mh, gD, N_grid)
        errorB = error_of_nlh(nlhB, N, N_grid)

    nstartC = [nstartA[0], nstartA[0] / nratio]
    nlhC = n_l_and_n_h(nstartC, ml, mh, gD, N_grid)
    while not nlhC[2]:
        nratio = nratio * nratioscale
        nratioscale = np.sqrt(nratioscale)
        nratio = nratio / nratioscale
        nstartC = [nstartA[0], nstartA[0] / nratio]
        nlhC = n_l_and_n_h(nstartC, ml, mh, gD, N_grid)
    errorC = error_of_nlh(nlhC, N, N_grid)

    while errorC > errorA:
        nratio = nratio * nratioscale
        nratioscale = np.sqrt(nratioscale)
        nratio = nratio / nratioscale
        nstartC = [nstartA[0], nstartA[0] / nratio]
        nlhC = n_l_and_n_h(nstartC, ml, mh, gD, N_grid)
        errorC = error_of_nlh(nlhC, N, N_grid)

    if errorB > errorC:
        nstartA = nstartC
        errorA = errorC
    else:
        nstartA = nstartB
        errorA = errorB

    '''after increasing g_D, decrease nscale and move until the error is small enough'''
    while errorA > max_error:

        flag_smallest = False
        while not flag_smallest:
            nstartB = [nstartA[0] * nlscale, nstartA[1]]
            nstartC = [nstartA[0], nstartA[0] / nratio]
            nstartD = [nstartA[0] / nlscale, nstartA[1]]
            nstartE = [nstartA[0], nstartA[0] / nratio * nratioscale**2]
            nlhB = n_l_and_n_h(nstartB, ml, mh, gD, N_grid)
            nlhC = n_l_and_n_h(nstartC, ml, mh, gD, N_grid)
            nlhD = n_l_and_n_h(nstartD, ml, mh, gD, N_grid)
            nlhE = n_l_and_n_h(nstartE, ml, mh, gD, N_grid)
            errorB = error_of_nlh(nlhB, N, N_grid)
            errorC = error_of_nlh(nlhC, N, N_grid)
            errorD = error_of_nlh(nlhD, N, N_grid)
            errorE = error_of_nlh(nlhE, N, N_grid)

            error_array = [errorA, errorB, errorC, errorD, errorE]
            min_index = np.argmin(error_array)

            if min_index == 0:
                flag_smallest = True
            elif min_index == 1:
                errorA = errorB
                nstartA = nstartB
            elif min_index == 2:
                errorA = errorC
                nstartA = nstartC
            elif min_index == 3:
                errorA = errorD
                nstartA = nstartD
            elif min_index == 4:
                errorA = errorE
                nstartA = nstartE
            else:
                print("unknown condition occur")

        print("nstart =", nstartA)

    nratio = nratio * nratioscale
    nratioscale = np.sqrt(nratioscale)
    nratio = nratio / nratioscale

'''plotting and show the result'''
nlhA = n_l_and_n_h(nstartA, ml, mh, gD, N_grid)

eps = epsilon(nlhA[0], gD, ml_phy, N_grid)

print("epsilon = 10^", np.log10(eps))

print("gscale =", gscale)
print("g_D =", gD)
print("nlscale =", nlscale)
print("nratioscale =", nratioscale)

print("error =", errorA)

fig, ax = plt.subplots()

r = np.linspace(0, 2, N_grid)

ax.semilogy(r, nl0, '--b', label="n_l, g_D=0")
ax.semilogy(r, nh0, '--r', label="n_h, g_D=0")
ax.semilogy(r, nlhA[0], '-b', label="n_l")
ax.semilogy(r, nlhA[1], '-r', label="n_h")
ax.set(xlabel='r/R_sun', ylabel='R_sun^2 n/R_core')
ax.legend()

plt.show()