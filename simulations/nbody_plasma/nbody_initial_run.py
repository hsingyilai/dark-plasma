"""
N-body simulation of a two-species dark plasma inside the Sun.

N heavy "north" and N light "south" dark magnetic monopoles move in the Sun's
gravitational field (enclosed mass from a fitted solar density profile) and
interact through pairwise Coulomb-like forces of strength g_D^2 / 4 pi: like
charges repel, opposite charges attract (direct O(N^2) summation).

Numerics and physics ingredients
  * semi-implicit (symplectic) Euler time stepping;
  * speeds capped at c = 1 (natural units);
  * stochastic coupling to the solar plasma: each step a particle is reset to
    the local thermal speed sqrt(3T/m) with probability ~ n_e(r)^3 dt;
  * reflecting spherical wall at r = 2 R_sun;
  * rescaled masses (m -> m R_sun N/N') so a few hundred simulated particles
    stand in for the ~1e33 trapped in the Sun;
  * checkpoint: the final state is saved to .npy files in the working
    directory so nbody_continue_run.py can resume from it.

Plots radial density histograms, the central-density history and the
trajectory of one particle of each species.

Run from this folder:  python nbody_initial_run.py
"""

import numpy as np
import random
import matplotlib.pyplot as plt

N = 100                # number of particles
Nstep = 100           # number of steps
p = 1                  # probability to turn into local temperature in dt=1 at r=0
dt = 0.1               # time step
Nratio = 10**(-24)     # N/N'
mh_physical = 10       # GeV
ml_physical = 0.01     # GeV
Rsun = 3.5 * 10**24    # GeV^-1
gD = 10**8            # dark magnetic coupling

mh = mh_physical * Rsun * Nratio
ml = ml_physical * Rsun * Nratio


# position, velocity and acceleration of dark monopoles
xN = np.zeros(N); yN = np.zeros(N); zN = np.zeros(N)
vxN = np.zeros(N); vyN = np.zeros(N); vzN = np.zeros(N)
axN = np.zeros(N); ayN = np.zeros(N); azN = np.zeros(N)

xS = np.zeros(N); yS = np.zeros(N); zS = np.zeros(N)
vxS = np.zeros(N); vyS = np.zeros(N); vzS = np.zeros(N)
axS = np.zeros(N); ayS = np.zeros(N); azS = np.zeros(N)



# initialize the position and velocity
for i in range(N):
    xN[i] = random.random() - 0.5
    yN[i] = random.random() - 0.5
    zN[i] = random.random() - 0.5

    xS[i] = random.random() - 0.5
    yS[i] = random.random() - 0.5
    zS[i] = random.random() - 0.5

    vxN[i] = 10**(-4) * (random.random() - 0.5)
    vyN[i] = 10**(-4) * (random.random() - 0.5)
    vzN[i] = 10**(-4) * (random.random() - 0.5)

    vxS[i] = 10**(-4) * (random.random() - 0.5)
    vyS[i] = 10**(-4) * (random.random() - 0.5)
    vzS[i] = 10**(-4) * (random.random() - 0.5)



xN_data = np.zeros(Nstep+1)   # track the x-position of the first north pole
xS_data = np.zeros(Nstep+1)

xN_data[0] = xN[0]
xS_data[0] = xS[0]

# count the density at the center
Nbin = 10   # number of bin in the plot
binr = np.linspace(0, 2, Nbin+1)
ncountN = np.zeros(Nbin)      # number density of north pole
ncountS = np.zeros(Nbin)      # number density of south pole

r2N = np.zeros(N)
r2S = np.zeros(N)

for i in range(N):
    r2N[i] = xN[i]**2 + yN[i]**2 + zN[i]**2
    r2S[i] = xS[i]**2 + yS[i]**2 + zS[i]**2


for j in range(N):
    if r2N[j] > 0 and r2N[j] < binr[1]**2:
        ncountN[0] += 1

    if r2S[j] > 0 and r2S[j] < binr[1]**2:
        ncountS[0] += 1


ncountN[0] = 3 * ncountN[0] / np.pi / (binr[1]**3) / 4
ncountS[0] = 3 * ncountS[0] / np.pi / (binr[1]**3) / 4


nN_data = [ncountN[0]]
nS_data = [ncountS[0]]


# temperature of the sun as function of z in unit of Rsun^-1 * (N'/N)
def temperature(z,Nratio):
    T0 = 4.6 * 10**18
    b1 = 2.821
    b2 = 33.13
    b3 = 5.4
    a4 = 1.003
    T1 = T0 * np.exp(-b1 * 0.84)
    T2 = T1 * np.exp(-b2 * 0.16)
    T3 = T2 * (2.5)**b3

    if z <= 0.84:

        T = T0 * np.exp(-b1 * z)

    elif z <= 1:

        T = T1 * np.exp(-b2 * (z - 0.84))

    elif z <= 1.005:

        T = T2

    elif z <= 1.008:

        T = T2 * ((z - a4) / (1.005 - a4))**b3

    else:

        T = T3

    return T * Nratio


# ratio of electron density compare to r=0
def neratio(z):
    a1 = 10.14
    a2 = 138.2
    a3 = 3177
    z1 = 0.92
    z2 = 1.006
    z3 = 1.003
    n1 = np.exp(-a1 * z1)
    n2 = n1 * np.exp(-a2 * (1 - z1))
    n3 = n2 * np.exp(-a3 * (z2 - 1))
    if z <= z1:
        n = np.exp(-a1 * z)
    elif z<= 1:
        n = n1 * np.exp(-a2 * (z - z1))
    elif z<= z2:
        n = n2 * np.exp(-a3 * (z - 1))
    else:
        n = n3 * (z2 - z3)/(z - z3)

    return n


def f(a, z):
    y = (2 - np.exp(-a * z) * (2 + a * z * (2 + a * z)))/(a**3)
    return y


def dUdr(z):
    if z == 0:
        return 0
    else:
        Rsun = 3.53299 * 10**24      #solar radius in GeV^-1
        rho0 = 9.56096 * 10**(-16)   #GeV^4
        rho1 = 8.49289 * 10**(-20)   #GeV^4
        Menc1 = 1.01552 * 10**57     #GeV
        Menc2 = 1.01152 * 10**57     #GeV
        z1 = 0.92
        a1 = 10.14
        a2 = 138.2
        G = 6.82968 * 10**(-39)      #GeV^-2

        if z <= z1:
            M = 4 * np.pi * Rsun**3 * rho0 * f(a1,z)
        elif z <= 1:
            M = Menc1 + 4 * np.pi * Rsun**3 * rho1 * f(a2,z)
        else:
            M = Menc2

        return M * G / Rsun / (z**2)


# acceleration on particle i caused by same sign of charge without gD^2/4pi and (N/N')
def arepulse(i, N, x, y, z, m):

    a = np.zeros(3)

    for j in range(N):
        if j != i:
            r = np.sqrt((x[i]-x[j])**2+(y[i]-y[j])**2+(z[i]-z[j])**2)
            if r > 0:
                a[0] += (x[i] - x[j]) / r**3
                a[1] += (y[i] - y[j]) / r**3
                a[2] += (z[i] - z[j]) / r**3

    return a / m


# acceleration on particle i caused by other sign charge without gD^2/4pi and (N/N')
def aNS(i, N, x, y, z, x2, y2, z2, m):

    a = np.zeros(3)

    for j in range(N):
        r = np.sqrt((x[i]-x2[j])**2+(y[i]-y2[j])**2+(z[i]-z2[j])**2)
        if r > 0:
            a[0] += (x[i] - x2[j]) / r**3
            a[1] += (y[i] - y2[j]) / r**3
            a[2] += (z[i] - z2[j]) / r**3

    return a / m


# run the simulation


for i in range(Nstep):

    # for storing acceleration caused by magnetic force
    amNx = np.zeros(N)
    amNy = np.zeros(N)
    amNz = np.zeros(N)

    amSx = np.zeros(N)
    amSy = np.zeros(N)
    amSz = np.zeros(N)

    # calculate magnetic acceleration
    for j in range(N):
        a = arepulse(j, N, xN, yN, zN, mh)
        amNx[j] = a[0]
        amNy[j] = a[1]
        amNz[j] = a[2]

        a = aNS(j, N, xN, yN, zN, xS, yS, zS, mh)
        amNx[j] += - a[0]
        amNy[j] += - a[1]
        amNz[j] += - a[2]

        a = arepulse(j, N, xS, yS, zS, ml)
        amSx[j] = a[0]
        amSy[j] = a[1]
        amSz[j] = a[2]

        a = aNS(j, N, xS, yS, zS, xN, yN, zN, ml)
        amSx[j] += - a[0]
        amSy[j] += - a[1]
        amSz[j] += - a[2]

    for j in range(N):
        r = np.sqrt(xN[j]**2 + yN[j]**2 + zN[j]**2)
        dUdrval = dUdr(r)
        axN[j] = - dUdrval * xN[j]/r + Nratio * gD**2 * amNx[j] / 4 / np.pi
        ayN[j] = - dUdrval * yN[j]/r + Nratio * gD**2 * amNy[j] / 4 / np.pi
        azN[j] = - dUdrval * zN[j]/r + Nratio * gD**2 * amNy[j] / 4 / np.pi

        vxN[j] += axN[j] * dt
        vyN[j] += ayN[j] * dt
        vzN[j] += azN[j] * dt

        v = np.sqrt(vxN[j] ** 2 + vyN[j] ** 2 + vzN[j] ** 2)
        if v > 1:
            vxN[j] = vxN[j] / v
            vyN[j] = vyN[j] / v
            vzN[j] = vzN[j] / v

        xN[j] += vxN[j] * dt
        yN[j] += vyN[j] * dt
        zN[j] += vzN[j] * dt

        if random.random() < p * neratio(r)**3 * dt:
            vratio = np.sqrt(3 * temperature(r, Nratio) / mh) / v
            vxN[j] = vxN[j] * vratio
            vyN[j] = vyN[j] * vratio
            vzN[j] = vzN[j] * vratio

        if r > 2:
            xN[j] = 4 * xN[j] / r - xN[j]
            yN[j] = 4 * yN[j] / r - yN[j]
            zN[j] = 4 * zN[j] / r - zN[j]
            v = np.sqrt(vxN[j] ** 2 + vyN[j] ** 2 + vzN[j] ** 2)
            vxN[j] = v * (- xN[j]) / r
            vyN[j] = v * (- yN[j]) / r
            vzN[j] = v * (- zN[j]) / r

        r = np.sqrt(xS[j]**2 + yS[j]**2 + zS[j]**2)
        dUdrval = dUdr(r)
        axS[j] = - dUdrval * xS[j]/r + Nratio * gD**2 * amSx[j] / 4 / np.pi
        ayS[j] = - dUdrval * yS[j]/r + Nratio * gD**2 * amSy[j] / 4 / np.pi
        azS[j] = - dUdrval * zS[j]/r + Nratio * gD**2 * amSz[j] / 4 / np.pi

        vxS[j] += axS[j] * dt
        vyS[j] += ayS[j] * dt
        vzS[j] += azS[j] * dt

        xS[j] += vxS[j] * dt
        yS[j] += vyS[j] * dt
        zS[j] += vzS[j] * dt

        v = np.sqrt(vxS[j] ** 2 + vyS[j] ** 2 + vzS[j] ** 2)
        if v > 1:
            vxS[j] = vxS[j] / v
            vyS[j] = vyS[j] / v
            vzS[j] = vzS[j] / v

        if random.random() < p * neratio(r)**3 * dt:
            v = np.sqrt(vxS[j]**2 + vyS[j]**2 + vzS[j]**2)
            vratio = np.sqrt(3 * temperature(r, Nratio) / ml) / v
            vxS[j] = vxS[j] * vratio
            vyS[j] = vyS[j] * vratio
            vzS[j] = vzS[j] * vratio

        if r > 2:
            xS[j] = 4 * xS[j] / r - xS[j]
            yS[j] = 4 * yS[j] / r - yS[j]
            zS[j] = 4 * zS[j] / r - zS[j]
            v = np.sqrt(vxS[j] ** 2 + vyS[j] ** 2 + vzS[j] ** 2)
            vxS[j] = v * (- xS[j]) / r
            vyS[j] = v * (- yS[j]) / r
            vzS[j] = v * (- zS[j]) / r


    xN_data[i + 1] = xN[0]
    xS_data[i + 1] = xS[0]




# count the number density distribution
# calculate distance

r2N = np.zeros(N)
r2S = np.zeros(N)

for i in range(N):
    r2N[i] = xN[i]**2 + yN[i]**2 + zN[i]**2
    r2S[i] = xS[i]**2 + yS[i]**2 + zS[i]**2


for i in range(0, Nbin-1):
    for j in range(N):
        if r2N[j] > binr[i]**2 and r2N[j] < binr[i+1]**2:
            ncountN[i] += 1

        if r2S[j] > binr[i]**2 and r2S[j] < binr[i+1]**2:
            ncountS[i] += 1

for i in range(Nbin):
    ncountN[i] = 3 * ncountN[i] / np.pi / (binr[i+1]**3 - binr[i]**3) / 4
    ncountS[i] = 3 * ncountS[i] / np.pi / (binr[i+1]**3 - binr[i]**3) / 4

nN_data.append(ncountN[0])
nS_data.append(ncountS[0])


fig, ax = plt.subplots(2, 3)


ax[0,0].bar(binr[0:Nbin], ncountN, width = 2 / Nbin, align='edge')
ax[0,0].set(xlabel='z', ylabel='n_N')
ax[0,0].set_yscale('log')
ax[1,0].bar(binr[0:Nbin], ncountS, width = 2 / Nbin, align='edge')
ax[1,0].set(xlabel='z', ylabel='n_S')
ax[1,0].set_yscale('log')

ax[0,1].plot(nN_data)
ax[0,1].set(xlabel='trial', ylabel='n_N(r=0)')
ax[1,1].plot(nS_data)
ax[1,1].set(xlabel='trial', ylabel='n_S(r=0)')

ax[0,2].plot(xN_data)
ax[0,2].set(xlabel='step', ylabel='x_N')
ax[1,2].plot(xS_data)
ax[1,2].set(xlabel='step', ylabel='x_S')


plt.show()

np.save('xN_data', xN)
np.save('yN_data', yN)
np.save('zN_data', zN)
np.save('xS_data', xS)
np.save('yS_data', yS)
np.save('zS_data', zS)
np.save('vxN_data', vxN)
np.save('vyN_data', vyN)
np.save('vzN_data', vzN)
np.save('vxS_data', vxS)
np.save('vyS_data', vyS)
np.save('vzS_data', vzS)
np.save('N_parameter', N)
np.save('Nratio_parameter', Nratio)
np.save('mh_phys_para', mh_physical)
np.save('ml_phys_para', ml_physical)
np.save('nN_data_save', nN_data)
np.save('nS_data_save', nS_data)
np.save('Nbin_parameter', Nbin)
