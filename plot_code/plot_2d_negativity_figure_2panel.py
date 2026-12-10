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

fig,ax = plt.subplots(2,1)
fig.set_size_inches(6,7)

cgpt = '#B01212' # color for GPT
csim = '#6A80C5' # color for gate-based decoder

markerN = '_'
markersize=7
insetmarkersize=5
markeredgewidth=2
insetmarkeredgewidth=1
capsize=0
linewidth=1.3

train_size = 78*10**6 # number of training data points
d = 5 #'distance between probe qubits + 1'

epoch_max = 19
cut_off = 1 # at least cut off the first point, since this is the initial loss before training

# Define theta indices to process
theta_indices = list(range(11))

# Convert theta_idx to actual theta values
theta_values_all = torch.linspace(0, torch.pi/2, 11)
theta_values = [theta_values_all[idx].item() for idx in theta_indices]

# 20 EPOCH TRAINING RUN

Nqc_final_mean = np.zeros((11))
Nqc_final_error = np.zeros((11))
# Data averaged over the final epoch
Nqc_epoch_mean = np.zeros((11))
Nqc_epoch_error = np.zeros((11))

for i, theta_idx in enumerate(theta_indices):
    # Also saved as f'test_files/test/test_records/neg_theta={i}_checkpoint={19}_epoch={19}.pt'
    filename = '2d_allsamples/gpt_20epoch_theta='+str(i)+'_N_values_d='+str(d)+'.pt'
    Nqc_final = torch.load(filename)
    # Compute mean and standard error
    Nqc_final_mean[i] = Nqc_final.mean().item()
    Nqc_final_error[i] = np.sqrt(Nqc_final.var().item()) / (Nqc_final.numel()**0.5)

ax[0].errorbar(theta_values_all/np.pi,Nqc_final_mean,yerr=Nqc_final_error,label='Neural network',marker=markerN, markersize=markersize, markeredgewidth=markeredgewidth, capsize=capsize, markeredgecolor=cgpt,color=cgpt, markerfacecolor='None',linewidth=linewidth)
ax[0].set_xticks([0,0.1,0.2,0.3,0.4,0.5])

# NEGATIVITY LOWER BOUND FROM GATE BASED MODEL, FIXED d (here 'd=5' is 'd=4' in convention used in paper)
decode_N2d_values = torch.load("2d_allsamples/decode_alltheta_N_values_d=5.pt") # shape: (11, len([0.0,0.1,0.2,0.3,0.4,0.5]), 10**6) (theta_range, eps_range, data_batch)
print(decode_N2d_values.shape)
eps_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
eps_index = 3

# Calculate means and standard deviations
decode_N2d_mean = decode_N2d_values.mean(dim=2)  # shape: (11, len([0.0,0.1,0.2,0.3,0.4,0.5]))
decode_N2d_std = ((decode_N2d_values**2).mean(dim=2)-decode_N2d_mean**2)/decode_N2d_values.shape[-1]**0.5
# Plot decode values
ax[0].errorbar(theta_values_all/np.pi, decode_N2d_mean[:, eps_index], yerr=decode_N2d_std[:, eps_index], label='Gate-based model' , marker=markerN, markersize=markersize, markeredgewidth=markeredgewidth, capsize=capsize, markeredgecolor=csim,color=csim, markerfacecolor='None',linewidth=linewidth)

# save panel A to .csv
A_to_save = [theta_values_all/np.pi,Nqc_final_mean,Nqc_final_error,decode_N2d_mean[:, eps_index],decode_N2d_std[:, eps_index]]
A_header = 'theta/pi, NN, error, GB, error'
np.savetxt("Fig4_A.csv", np.column_stack(A_to_save), delimiter=",", header=A_header, comments="")

# NEGATIVITY LOWER BOUND FROM GATE BASED MODEL FOR VARIOUS d and theta = 0.2
decode_N2d_vary_d = torch.cat([torch.load(f"2d_allsamples/decode_theta=4_N_values_d={3}.pt"),
                             torch.load(f"2d_allsamples/decode_theta=4_N_values_d={4}.pt"),
                             torch.load(f"2d_allsamples/decode_alltheta_N_values_d={5}.pt")[4].unsqueeze(0),
                             torch.load(f"2d_allsamples/decode_theta=4_N_values_d={6}.pt")])
# NEGATIVITY LOWER BOUND FROM 10 EPOCH TRAINING FOR VARIOUS d and theta = 0.2
# THESE TRAINED MODELS ARE DISTINCT FROM THOSE USED IN PANEL A
gpt_N2d_vary_d = torch.cat([torch.load(f"2d_allsamples/gpt_10epoch_theta=4_N_values_d={3}.pt",map_location=torch.device('cpu')),
                          torch.load(f"2d_allsamples/gpt_10epoch_theta=4_N_values_d={4}.pt",map_location=torch.device('cpu')),
                          torch.load(f"2d_allsamples/gpt_10epoch_alltheta_N_values_d={5}.pt",map_location=torch.device('cpu'))[4].unsqueeze(0),
                          torch.load(f"2d_allsamples/gpt_10epoch_theta=4_N_values_d={6}.pt",map_location=torch.device('cpu'))])

# Calculate statistics for each dataset
decode_N2d_mean_vary_d = decode_N2d_vary_d.mean(dim=2)  # shape: (4, len([0.0,0.1,0.2,0.3,0.4,0.5]))
decode_N2d_std_vary_d = ((decode_N2d_vary_d**2).mean(dim=2)-decode_N2d_mean_vary_d**2)/decode_N2d_vary_d.shape[-1]**0.5
gpt_N2d_mean_vary_d = gpt_N2d_vary_d.mean(dim=1)
gpt_N2d_std_vary_d = ((gpt_N2d_vary_d**2).mean(dim=1)-gpt_N2d_mean_vary_d**2)/gpt_N2d_vary_d.shape[-1]**0.5

# Plot decode values for each epsilon
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']  # Different colors for each epsilon
markers = ['o', 's', '^', 'D', 'v', '<']  # Different markers for each epsilon

# distances
d = torch.tensor([3,4,5,6])-1  # N.B. we shifted our convetion, so e.g. 'd=5' in a filename is 'd=4' in the paper
ax[1].errorbar(d, gpt_N2d_mean_vary_d, yerr=gpt_N2d_std_vary_d, label='GPT', marker=markerN, markersize=insetmarkersize, markeredgewidth=insetmarkeredgewidth, capsize=capsize, markeredgecolor=cgpt,color=cgpt, markerfacecolor='None',linewidth=linewidth)
ax[1].errorbar(d, decode_N2d_mean_vary_d[:, eps_index], yerr=decode_N2d_std_vary_d[:, eps_index], marker=markerN, markersize=markersize, markeredgewidth=markeredgewidth, capsize=capsize, markeredgecolor=csim, color=csim, markerfacecolor='None',linewidth=linewidth)

# save panel B to .csv
B_to_save = [d,gpt_N2d_mean_vary_d,gpt_N2d_std_vary_d,decode_N2d_mean_vary_d[:, eps_index],decode_N2d_std_vary_d[:, eps_index]]
B_header = 'd, NN, error, GB, error'
np.savetxt("Fig4_B.csv", np.column_stack(B_to_save), delimiter=",", header=B_header, comments="")

ax[0].legend(frameon=False,loc='center right',fontsize=12)

ax[0].set_xlim(-0.02,0.52)
ax[0].plot([-0.1,0.6],[0,0],color='grey',linestyle=':',zorder=-1)
ax[1].plot([-3,8],[0,0],color='grey',linestyle=':',zorder=-1)
ax[1].set_xticks([2,3,4,5])
ax[1].set_xlim(1.9,5.1)

ax[0].set_xlabel(r'Measurement basis $\theta/\pi$',fontsize=14)
#ax.set_ylabel(r'$\overline{N^{\mathsf{QC}}_{\mathsf{m}}}$',fontsize=14)
ax[0].set_ylabel(r'Negativity bound $\overline{N^{\mathsf{QC}}_{\mathsf{m}}}$',fontsize=14)
ax[1].set_ylabel(r'Negativity bound $\overline{N^{\mathsf{QC}}_{\mathsf{m}}}$',fontsize=14)
ax[1].set_xlabel(r'Probe separation $d$',fontsize=14)

plt.tight_layout()
#plt.savefig('20250902_2d_Nfig.pdf',dpi=600,transparent=True)
plt.show()
