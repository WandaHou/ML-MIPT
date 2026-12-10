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

fig,axs = plt.subplots(1,1)#width_ratios=[1,2])
fig.set_size_inches(6,4)
ax0ins = inset_axes(axs,width="100%",height="100%",loc='upper right',bbox_to_anchor=(0.6, 0.57, 0.38, 0.38),bbox_transform=axs.transAxes)

cgpt,csim,cmps = '#B01212','#6A80C5','orange'
markerN,markerI,markerS = '_','_','_'
markersize=7
insetmarkersize=5
markeredgewidth=2
insetmarkeredgewidth=1
capsize=0
linewidth=1

# IMPORT NEGATIVITY DATA
mps_N_values = torch.load("1d_data/mps_N_values.pt").detach().cpu().numpy() # shape: (len(range(4,36,2)), 10**6)
gpt_N_values = torch.load("1d_data/gpt_N_values.pt").detach().cpu().numpy() # shape: (len(range(4,36,2)), 10**6)
ps_N_values = torch.load("1d_data/ps_N_values.pt").detach().cpu().numpy() # shape: (len(range(4,36,2)), 10**6)
decode_N_values = torch.load("1d_data/decode_N_values.pt").detach().cpu().numpy() # shape: (len(range(4,36,2)), len([0.1,0.2,0.3,0.4,0.5]), 10**6), second idx refers to the eps in depolarization

# IMPORT ENTROPY DATA
mps_S_values = torch.load("1d_data/mps_S_values.pt").detach().cpu().numpy()/np.log(2) #MPS
gpt_S_values = torch.load("1d_data/gpt_S_values.pt").detach().cpu().numpy()/np.log(2) #GPT
ps_S_values = torch.load("1d_data/ps_S_values.pt").detach().cpu().numpy()/np.log(2)
decode_S_values = torch.load("1d_data/decode_S_values.pt").detach().cpu().numpy()/np.log(2) #GATE-BASED # shape: (len(range(4,36,2)), len([0.1,0.2,0.3,0.4,0.5]), 10**6)

# LENGTH OF 1D CHAIN; PROBES AT ENDS OF CHAIN
x = torch.arange(4, 36, 2)  # x-axis values

# Calculate statistics for each dataset
mps_N_mean = mps_N_values.mean(axis=1)
mps_N_std = ((mps_N_values**2).mean(axis=1)-mps_N_mean**2)/mps_N_values.shape[-1]**0.5
gpt_N_mean = gpt_N_values.mean(axis=1)
gpt_N_std = ((gpt_N_values**2).mean(axis=1)-gpt_N_mean**2)/gpt_N_values.shape[-1]**0.5
# Calculate means and standard deviations for decode_N_values for each epsilon value
decode_N_mean = decode_N_values.mean(axis=2)  # shape: (len(range(4,36,2)), len([0.1,0.2,0.3,0.4,0.5]))
decode_N_std = ((decode_N_values**2).mean(axis=2) - decode_N_mean**2)/decode_N_values.shape[-1]**0.5  # shape: (len(range(4,36,2)), len([0.1,0.2,0.3,0.4,0.5]))

# Calculate statistics for each dataset
mps_S_mean = mps_S_values.mean(axis=1)
mps_S_std = ((mps_S_values**2).mean(axis=1)-mps_S_mean**2)/mps_S_values.shape[-1]**0.5
gpt_S_mean = gpt_S_values.mean(axis=1)
gpt_S_std = ((gpt_S_values**2).mean(axis=1)-gpt_S_mean**2)/gpt_S_values.shape[-1]**0.5
# Calculate means and standard deviations for decode_S_values for each epsilon value
decode_S_mean = decode_S_values.mean(axis=2)  # shape: (len(range(4,36,2)), len([0.1,0.2,0.3,0.4,0.5]))
decode_S_std = ((decode_S_values**2).mean(axis=2) - decode_S_mean**2)/decode_S_values.shape[-1]**0.5  # shape: (len(range(4,36,2)), len([0.1,0.2,0.3,0.4,0.5]))

# Values from gate-based model for each epsilon
eps_values = [0.1, 0.2, 0.3, 0.4, 0.5] # Degree of artificial depolarization
eps_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']  # Different colors for each epsilon
markers = ['D', 'v', '<', '>', 'p']  # Different markers for each epsilon

# PLOT NEGATIVITY LOWER BOUND IN MAIN PANEL
axs.errorbar(x, mps_N_mean, yerr=mps_N_std, label='Tensor network', marker=markerN, markersize=markersize, markeredgewidth=markeredgewidth, capsize=capsize, markeredgecolor=cmps,color=cmps, markerfacecolor='None',linewidth=linewidth)
axs.errorbar(x, gpt_N_mean, yerr=gpt_N_std, label='Neural network', marker=markerN, markersize=markersize, markeredgewidth=markeredgewidth, capsize=capsize, markeredgecolor=cgpt,color=cgpt, markerfacecolor='None',linewidth=linewidth)

for i, (eps, color, marker) in enumerate(zip(eps_values, eps_colors, markers)):
    if eps == 0.3: # ONLY PLOT FOR ONE VALUE OF eps
        print(i)
        axs.errorbar(x, decode_N_mean[:, i], yerr=decode_N_std[:, i],
                    label=f'Gate-based model',
                    marker=markerN, markersize=markersize, markeredgewidth=markeredgewidth, capsize=capsize, markeredgecolor=csim,color=csim, markerfacecolor='None',linewidth=linewidth)
axs.legend(loc='lower left',bbox_to_anchor=(0.02, 0.06, 0.38, 0.38),frameon=False,fontsize=12)

# PLOT QC ENTROPY (ENTROPY UPPER BOUND) IN INSET
ax0ins.errorbar(x, mps_S_mean, yerr=mps_S_std, label='MPS', marker=markerS, markersize=insetmarkersize, markeredgewidth=insetmarkeredgewidth, capsize=capsize, markeredgecolor=cmps,color=cmps, markerfacecolor='None',linewidth=linewidth)
ax0ins.errorbar(x, gpt_S_mean, yerr=gpt_S_std, label='GPT', marker=markerS, markersize=insetmarkersize, markeredgewidth=insetmarkeredgewidth, capsize=capsize, markeredgecolor=cgpt,color=cgpt, markerfacecolor='None',linewidth=linewidth)

print(eps_values)
for i, (eps, color, marker) in enumerate(zip(eps_values, eps_colors, markers)):
    if eps == 0.3: # ONLY PLOT FOR ONE VALUE OF eps
        ax0ins.errorbar(x, decode_S_mean[:, i], yerr=decode_S_std[:, i],
                    label=f'Decode (ε={eps})',
                    marker=markerS, markersize=insetmarkersize, markeredgewidth=insetmarkeredgewidth, capsize=capsize, markeredgecolor=csim,color=csim, markerfacecolor='None',linewidth=linewidth)

# Customize the plot
axs.set_xlabel(r'System length $L$', fontsize=14)
axs.set_ylabel(r'Negativity bound $\overline{N^{\mathsf{QC}}_{\mathsf{m}}}$', fontsize=14)
axs.set_xticks([0,10,20,30])
axs.minorticks_on()

ax0ins.set_xlabel(r'$L$', fontsize=14)
ax0ins.set_ylabel(r'Entropy bound $\overline{S^{\mathsf{QC}}_{\mathsf{m}}}$', fontsize=12)
ax0ins.set_ylim(0,2)
ax0ins.set_xlim(0,35)
ax0ins.set_xticks([0,10,20,30])

axs.set_ylim(-0.03,0.57)
axs.set_xlim(0,35)

axs.plot([-3,40],[0,0],color='grey',linestyle=':',zorder=-1)
axs.set_xlim(0,36)

plt.tight_layout()
#plt.savefig('20250815_1dfig.pdf',dpi=600,transparent=True)
plt.show()

Nlist = [x,mps_N_mean,mps_N_std,gpt_N_mean,gpt_N_std,decode_N_mean[:, 2],decode_N_std[:, 2]]
Slist = [x,mps_S_mean,mps_S_std,gpt_S_mean,gpt_S_std,decode_S_mean[:, 2],decode_S_std[:, 2]]
# convert to .csv; x,y1,y1err,y2,y2err,y3,y3err...
np.savetxt("Fig2_main.csv", np.column_stack(Nlist), delimiter=",", header="L,TN,TN_error,NN,NN_error,GB,GB_err", comments="")
np.savetxt("Fig2_inset.csv", np.column_stack(Slist), delimiter=",", header="L,TN,TN_error,NN,NN_error,GB,GB_err", comments="")
