import numpy as np
import random
import matplotlib.pyplot as plt


from molecular_clocks import Molecular_Clocks, get_clock_angles, get_order_param
from plotting import plot_series, progress_bar
from clock_video import animate_clocks

def critical_omega(ex_energy, k):
    omega = 2*k/(ex_energy-2)
    return omega


random.seed(42)
number_of_clocks=16
number_of_states=300
k=0.5
gamma=2
ex_energy=10
omega = critical_omega(ex_energy,k)*4

MC = Molecular_Clocks(number_of_clocks, number_of_states, k, gamma=gamma, omega=omega, ex_energy=ex_energy)

MC.async_mix()

angles_init = MC.clock_angles()

N_steps=15000
t_arr=[]
r_arr = []

angles_arr = [angles_init.copy()]
swaps_arr = [[]]

for idx in range(N_steps):
    progress_bar(idx, N_steps)
    swaps = MC.full_step()
    angles = MC.clock_angles()

    r_arr.append(MC.order_parameter())

    angles_arr.append(angles.copy())
    swaps_arr.append(swaps.copy())

    step_idx=idx/N_steps
    t_arr.append(step_idx)

fig, ax = plot_series(t_arr, r_arr, "Time (a.u.)", "Order Parameter (r)", "Order parameter evolution", show=False)

ax.set_ylim(0,1)
plt.show()



animate_clocks(16, (4,4), angles_arr, swaps_arr, filename="16clock.mp4", fps=30, frame_stride=10)
