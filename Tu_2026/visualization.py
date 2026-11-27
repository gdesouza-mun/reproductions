import numpy as np
import random
import matplotlib.pyplot as plt


from molecular_clocks import Molecular_Clocks, get_clock_angles, get_order_param
from plotting import plot_series, progress_bar

def critical_omega(ex_energy, k):
    omega = 2*k/(ex_energy-2)
    return omega

# number_of_clocks=100
# number_of_states=50
# k= 0.5
# gamma= 2
# ex_energy=3
# omega = critical_omega(ex_energy,k)

# MC = Molecular_Clocks(number_of_clocks, number_of_states, k, gamma=gamma, omega=omega, ex_energy=ex_energy)



N_steps=1000
t_arr=[]
r_arr = []

for idx in range(N_steps):
    progress_bar(idx, N_steps)
    MC.full_step()

    r_arr.append(MC.order_parameter())

    step_idx=idx/N_steps
    t_arr.append(step_idx)

# fig, ax = plot_series(t_arr, r_arr, "Time (a.u.)", "Order Parameter (r)", "Order parameter evolution", show=False)

# ax.set_ylim(0,1)
# plt.show()


#Plots
# Omega crit no forcing
# Omega Crit 2xforcing
# Omega Crit 10xForcing


#Plots Gamma = 2
# Omega 0
# Omega Crit
# Omega 2crit
# Omega 10crit
