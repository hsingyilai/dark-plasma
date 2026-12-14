"""
Prototype of the 4th-order Runge-Kutta integrator used in the two-fluid solvers.

Integrates the single-species hydrostatic density equation written as a
2nd-order ODE in toy units,

    n'' = -m n + (n'/n - 2/z) n',      n(0) = 1,  n'(0) = 0,

taking the first step separately so the 1/z term is never evaluated at z = 0.
Written to compare RK4 against the forward-Euler integration before upgrading
the two-fluid shooting solver.
"""

import numpy as np
import matplotlib.pyplot as plt

m = 1
N_grid = 10
n = np.zeros(N_grid)
z = np.linspace(0, 2, N_grid)

dz = 2 / (N_grid - 1)
n[0] = 1
u = 0

'''Runge-Kutta method'''

kn1 = u
ku1 = - m * n[0]

kn2 = u + ku1 / 2 * dz
ku2 = - m * (n[0] + kn1 / 2 * dz) + ((u + ku1 / 2 * dz) / (n[0] + kn1 / 2 * dz) - 2 / (z[0] + dz / 2)) * (u + ku1 / 2 * dz)

kn3 = u + ku2 / 2 * dz
ku3 = - m * (n[0] + kn2 / 2 * dz) + ((u + ku2 / 2 * dz) / (n[0] + kn2 / 2 * dz) - 2 / (z[0] + dz / 2)) * (u + ku2 / 2 * dz)

kn4 = u + ku3 * dz
ku4 = -m * (n[0] + kn3 * dz) + ((u + ku3 * dz) / (n[0] + kn3 * dz) - 2 / (z[0] + dz)) * (u + ku3 * dz)


n[1] = n[0] + (kn1 + 2 * kn2 + 2 * kn3 + kn4) / 6 * dz
u += (ku1 + 2 * ku2 + 2 * ku3 + ku4) / 6 * dz


for i in range(1, N_grid - 1):

    kn1 = u
    ku1 = - m * n[i] + (u - 2 / z[i]) * u / n[i]

    kn2 = u + ku1 / 2 * dz
    ku2 = - m * (n[i] + kn1 / 2 * dz) + (u + ku1 / 2 * dz - 2 / (z[i] + dz / 2)) * (u + ku1 / 2 * dz) / (
                n[i] + kn1 / 2 * dz)

    kn3 = u + ku2 / 2 * dz
    ku3 = - m * (n[i] + kn2 / 2 * dz) + (u + ku2 / 2 * dz - 2 / (z[i] + dz / 2)) * (u + ku2 / 2 * dz) / (
                n[i] + kn2 / 2 * dz)

    kn4 = u + ku3 * dz
    ku4 = -m * (n[i] + kn3 * dz) + (u + ku3 * dz - 2 / (z[i] + dz)) * (u + ku3 * dz) / ((n[i] + kn3 * dz))

    n[i + 1] = n[i] + (kn1 + 2 * kn2 + 2 * kn3 + kn4) / 6 * dz
    u += (ku1 + 2 * ku2 + 2 * ku3 + ku4) / 6 * dz



print(n[N_grid - 1])

fig, ax = plt.subplots()

ax.semilogy(z, n, '-k', label="Runge-Kutta")
ax.set(xlabel='r/R_sun', ylabel='n')
ax.legend()

plt.show()

