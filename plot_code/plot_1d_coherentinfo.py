#1d2d figure
import torch
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import rc,cm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

mpl.rcParams.update({
    "text.usetex": True,                      # Use LaTeX to render text
    "font.family": "serif",                   # Default to serif font
    "font.serif": ["Computer Modern Roman"],  # LaTeX default serif font
    "axes.unicode_minus": False,                # Fix for minus sign in math
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'axes.linewidth': 1.5
})

fig,axs = plt.subplots(1,2)#width_ratios=[1,2])
fig.set_size_inches(12,4)

# 1D
cgpt,cpost,csim,cmps = '#B01212','green','#6A80C5','orange'
markerN,markerI,markerS = '_','_','_'
markersize=7
insetmarkersize=5
markeredgewidth=2
insetmarkeredgewidth=1
capsize=0
linewidth=1

# COHERENT INFO

mps_I_values = torch.load("1d_data/mps_I_values.pt") # shape: (len(range(4,36,2)), 10**6)
gpt_I_values = torch.load("1d_data/gpt_I_values.pt") # shape: (len(range(4,36,2)), 10**6)
ps_I_values = torch.load("1d_data/ps_I_values.pt") # shape: (len(range(4,36,2)), 10**6)
decode_I_values = torch.load("1d_data/decode_I_values.pt") # shape: (len(range(4,36,2)), len([0.1,0.2,0.3,0.4,0.5]), 10**6), second idx refers to the eps in depolarization

mps_N_values = torch.load("1d_data/mps_N_values.pt") # shape: (len(range(4,36,2)), 10**6)
gpt_N_values = torch.load("1d_data/gpt_N_values.pt") # shape: (len(range(4,36,2)), 10**6)
ps_N_values = torch.load("1d_data/ps_N_values.pt") # shape: (len(range(4,36,2)), 10**6)
decode_N_values = torch.load("1d_data/decode_N_values.pt") # shape: (len(range(4,36,2)), len([0.1,0.2,0.3,0.4,0.5]), 10**6), second idx refers to the eps in depolarization

# Calculate means and standard deviations
x = torch.arange(4, 36, 2)  # x-axis values

# Calculate statistics for each dataset
mps_I_mean = mps_I_values.mean(dim=1)/np.log(2)
mps_I_std = (((mps_I_values**2).mean(dim=1)-mps_I_mean**2)/mps_I_values.shape[-1]**0.5)/np.log(2)
gpt_I_mean = gpt_I_values.mean(dim=1)/np.log(2)
gpt_I_std = (((gpt_I_values**2).mean(dim=1)-gpt_I_mean**2)/gpt_I_values.shape[-1]**0.5)/np.log(2)
ps_I_mean = ps_I_values.mean(dim=1)/np.log(2)
ps_I_std = (((ps_I_values**2).mean(dim=1)-ps_I_mean**2)/ps_I_values.shape[-1]**0.5)/np.log(2)
# Calculate means and standard deviations for decode_N_values for each epsilon value
decode_I_mean = decode_I_values.mean(dim=2)/np.log(2)  # shape: (len(range(4,36,2)), len([0.1,0.2,0.3,0.4,0.5]))
decode_I_std = (((decode_I_values**2).mean(dim=2) - decode_I_mean**2)/decode_I_values.shape[-1]**0.5)/np.log(2)  # shape: (len(range(4,36,2)), len([0.1,0.2,0.3,0.4,0.5]))

# Calculate statistics for each dataset
mps_N_mean = mps_N_values.mean(dim=1)
mps_N_std = ((mps_N_values**2).mean(dim=1)-mps_N_mean**2)/mps_N_values.shape[-1]**0.5
gpt_N_mean = gpt_N_values.mean(dim=1)
gpt_N_std = ((gpt_N_values**2).mean(dim=1)-gpt_N_mean**2)/gpt_N_values.shape[-1]**0.5
ps_N_mean = ps_N_values.mean(dim=1)
ps_N_std = ((ps_N_values**2).mean(dim=1)-ps_N_mean**2)/ps_N_values.shape[-1]**0.5
# Calculate means and standard deviations for decode_N_values for each epsilon value
decode_N_mean = decode_N_values.mean(dim=2)  # shape: (len(range(4,36,2)), len([0.1,0.2,0.3,0.4,0.5]))
decode_N_std = ((decode_N_values**2).mean(dim=2) - decode_N_mean**2)/decode_N_values.shape[-1]**0.5  # shape: (len(range(4,36,2)), len([0.1,0.2,0.3,0.4,0.5]))

# include post-selection results in SI
axs[0].errorbar(x, ps_I_mean, yerr=ps_N_std, label='Classification', marker=markerN, markersize=markersize, markeredgewidth=markeredgewidth, capsize=capsize, markeredgecolor=cpost,color=cpost, markerfacecolor='None',linewidth=linewidth,zorder=-1)
# Plot each dataset with error bars
axs[0].errorbar(x, mps_I_mean, yerr=mps_I_std, label='Tensor network', marker=markerN, markersize=markersize, markeredgewidth=markeredgewidth, capsize=capsize, markeredgecolor=cmps,color=cmps, markerfacecolor='None',linewidth=linewidth)
axs[0].errorbar(x, gpt_I_mean, yerr=gpt_I_std, label='Neural network', marker=markerN, markersize=markersize, markeredgewidth=markeredgewidth, capsize=capsize, markeredgecolor=cgpt,color=cgpt, markerfacecolor='None',linewidth=linewidth)

axs[1].errorbar(x, ps_N_mean, yerr=ps_N_std, label='Classification', marker=markerN, markersize=markersize, markeredgewidth=markeredgewidth, capsize=capsize, markeredgecolor=cpost,color=cpost, markerfacecolor='None',linewidth=linewidth,zorder=-1)
axs[1].errorbar(x, mps_N_mean, yerr=mps_N_std, label='Tensor network', marker=markerN, markersize=markersize, markeredgewidth=markeredgewidth, capsize=capsize, markeredgecolor=cmps,color=cmps, markerfacecolor='None',linewidth=linewidth)
axs[1].errorbar(x, gpt_N_mean, yerr=gpt_N_std, label='Neural network', marker=markerN, markersize=markersize, markeredgewidth=markeredgewidth, capsize=capsize, markeredgecolor=cgpt,color=cgpt, markerfacecolor='None',linewidth=linewidth)


# Plot decode values for each epsilon
eps_values = [0.1, 0.2, 0.3, 0.4, 0.5]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']  # Different colors for each epsilon
markers = ['D', 'v', '<', '>', 'p']  # Different markers for each epsilon

for i, (eps, color, marker) in enumerate(zip(eps_values, colors, markers)):
    if eps == 0.3:
        axs[0].errorbar(x, decode_I_mean[:, i], yerr=decode_I_std[:, i],
                    label=f'Gate-based model',
                    marker=markerN, markersize=markersize, markeredgewidth=markeredgewidth, capsize=capsize, markeredgecolor=csim,color=csim, markerfacecolor='None',linewidth=linewidth)

for i, (eps, color, marker) in enumerate(zip(eps_values, colors, markers)):
    if eps == 0.3:
        axs[1].errorbar(x, decode_N_mean[:, i], yerr=decode_N_std[:, i],
                    label=f'Gate-based model',
                    marker=markerN, markersize=markersize, markeredgewidth=markeredgewidth, capsize=capsize, markeredgecolor=csim,color=csim, markerfacecolor='None',linewidth=linewidth)


axs[0].legend(loc='lower left',bbox_to_anchor=(0.02, 0.06, 0.38, 0.38),frameon=False,fontsize=12)
axs[1].legend(loc='lower left',bbox_to_anchor=(0.02, 0.06, 0.38, 0.38),frameon=False,fontsize=12)

# Customize the plot
axs[0].set_xlabel(r'System length $L$', fontsize=14)
axs[0].set_ylabel(r'Coherent information', fontsize=14)

axs[1].set_xlabel(r'System length $L$', fontsize=14)
axs[1].set_ylabel(r'Negativity', fontsize=14)

axs[0].set_xticks([0,10,20,30])
axs[0].minorticks_on()
axs[0].set_xlim(0,35)
axs[0].plot([-3,40],[0,0],color='grey',linestyle=':',zorder=-1)
axs[1].plot([-3,40],[0,0],color='grey',linestyle=':',zorder=-1)
axs[0].set_xlim(0,36)
axs[1].set_xlim(0,36)
axs[1].set_ylim(-0.03,0.57)
axs[0].set_xticks([0,10,20,30])
axs[0].minorticks_on()
axs[1].set_xticks([0,10,20,30])
axs[1].minorticks_on()

# Adjust layout to prevent legend cutoff
plt.tight_layout()
#plt.savefig('20250901_1d_SI_fig.pdf',dpi=600,transparent=True)
plt.show()
