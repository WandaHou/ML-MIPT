#2d vN figure
import torch
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import rc,cm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.optimize import curve_fit
linfit = lambda x,a,b: a*x+b

mpl.rcParams.update({
    "text.usetex": True,                      # Use LaTeX to render text
    "font.family": "serif",                   # Default to serif font
    "font.serif": ["Computer Modern Roman"],  # LaTeX default serif font
    "axes.unicode_minus": False,                # Fix for minus sign in math
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'axes.linewidth': 1.5
})

fig,axs = plt.subplots(1,6,width_ratios=[1,1,0.2,0.85,0.18,1])
axs[2].set_visible(False)
axs[4].set_visible(False)
axs[1].sharey(axs[0])

fig.set_size_inches(12,4)
cgpt,csim = '#B01212','#6A80C5'

markerN,markerS,markerL = 'o','o','o'
markersize=5
insetmarkersize=5
markeredgewidth=1
insetmarkeredgewidth=1
capsize=0
linewidth=1.3

# ML data
train_size = 78*10**6
# VARY TRAINING TIME
d = 5 # distance between probe qubits

epoch_max = 19
all_t = 0.05*np.arange(401)
sample_fractions = np.array([0.015625,0.03125,0.0625,0.125,0.25,0.5,1])
samples = sample_fractions*train_size
# Define theta indices to process
thetas = np.arange(11)*np.pi*0.05

# Data for the final model
Sqc_final_mean = np.zeros((11))
Sqc_final_error = np.zeros((11))
Nqc_final_mean = np.zeros((11))
Nqc_final_error = np.zeros((11))

# Data averaged over the final epoch
Sqc_epoch_mean = np.zeros((11))
Sqc_epoch_error = np.zeros((11))
Nqc_epoch_mean = np.zeros((11))
Nqc_epoch_error = np.zeros((11))

# drops from epoch t to 20
t_gradients,t_offsets = np.zeros((2,11)),np.zeros((2,11))
n_gradients,n_offsets = np.zeros((2,11)),np.zeros((2,11))

thetanames = ['0.00','0.05','0.10','0.15','0.20','0.25','0.30','0.35','0.40','0.45','0.50']
thetaheights = [0,0.23,0.33,0.44,0.6,0.91,1.36,1.69,1.86,1.97,0] # plot panel A

# vary training time from 0 to 20 epochs with all samples
# .csv files
A_to_save = [all_t]
A_header = 't (epochs)'
for i in range(thetas.shape[0]):

    Sqc_filename = '2d_allsamples/gpt_20epoch_theta='+str(i)+'_S_values_d='+str(d)+'.pt'
    # Also saved as f'test_files/test/test_records/Sqc_theta={i}_checkpoint={19}_epoch={19}.pt'
    Sqc_final = torch.load(Sqc_filename,map_location=torch.device('cpu'))

    Nqc_filename = '2d_allsamples/gpt_20epoch_theta='+str(i)+'_N_values_d='+str(d)+'.pt'
    # Also saved as f'test_files/test/test_records/neg_theta={i}_checkpoint={19}_epoch={19}.pt'
    Nqc_final = torch.load(Nqc_filename,map_location=torch.device('cpu'))

    # Compute mean and standard error
    Sqc_final_mean[i] = Sqc_final.mean().item()/np.log(2)
    Sqc_final_error[i] = (np.sqrt(Sqc_final.var().item()) / (Sqc_final.numel()**0.5))/np.log(2)
    Nqc_final_mean[i] = Nqc_final.mean().item()
    Nqc_final_error[i] = np.sqrt(Nqc_final.var().item()) / (Nqc_final.numel()**0.5)

    # training-time resolved data
    l_test = torch.load(f'record/epoch={epoch_max}_d={d}_theta_idx={i}_size{train_size}_test.pt')
    Sqc_test = l_test['msk off Sqc']/np.log(2)
    Nqc_test = l_test['msk off Neg']

    # gradient computed from 0.5 to 5 epochs
    t_to_fit = 0.05*np.arange(10,101)
    Sqc_to_fit = Sqc_test[10:101]
    t_popt,t_pcov = curve_fit(linfit,np.log(t_to_fit)/np.log(2),Sqc_to_fit)
    t_gradients[0,i],t_offsets[0,i] = t_popt[0],t_popt[1]
    t_gradients[1,i],t_offsets[1,i] = np.sqrt(t_pcov[0,0]),np.sqrt(t_pcov[1,1])

    # plot the training figure
    if i != 0 and i != 10:
        axs[0].plot(all_t,Sqc_test,color=cm.Oranges(0.05+i/11),linewidth=linewidth,label=str(thetas[i]/np.pi)[:4])#label=str(theta_values_all[i]/np.pi))
        axs[0].plot(all_t,t_gradients[0,i]*np.log(all_t)/np.log(2)+t_offsets[0,i],color=cm.Oranges(0.05+i/11),linestyle=':')
        axs[0].text(24,thetaheights[i],thetanames[i],color=cm.Oranges(0.05+i/11),fontsize=12)
        A_to_save.append(Sqc_test)
        A_header += ', theta/pi = '+str(0.05*i)[:4]
print(A_header)
np.savetxt("Fig3_A.csv", np.column_stack(A_to_save), delimiter=",", header=A_header, comments="")

axs[0].text(23,1.14,r'$\theta/\pi$',color='k',fontsize=14)
axs[0].set_ylabel(r'Entropy upper bound $\overline{S^{\mathsf{QC}}_{\mathsf{m}}}$',fontsize=14)
axs[0].set_xlabel(r'Training time $t$ (epochs)',fontsize=14)
axs[0].set_xscale('log')
axs[0].set_ylim(-0.02,2.05)
axs[0].set_yticks([0,0.5,1.0,1.5,2.0])
axs[0].set_xlim(0.03,65)

# vary sample number with 10 epochs training
B_to_save = [samples]
B_header = 'samples'
for i in range(thetas.shape[0]):

    theta = thetas[i]
    filename = '2d_10epochs_varysample/Sqc_theta'+str(i)+'.npy'
    D = np.load(filename)
    print(D.shape)
    Sqc_vary_n = D[1]/np.log(2)
    Sqc_vary_n_error = D[2]/np.log(2)
    axs[1].errorbar(samples,Sqc_vary_n,yerr=Sqc_vary_n_error,
                        marker=markerS, markersize=markersize, markeredgewidth=markeredgewidth, capsize=capsize, markeredgecolor = cm.Oranges(0.05+i/11), linestyle='None', markerfacecolor='None',linewidth=linewidth)

    B_to_save.append(Sqc_vary_n)
    B_to_save.append(Sqc_vary_n_error)
    B_header += ', theta/pi = '+str(0.05*i)[:4]+', error'

    n_popt,n_pcov = curve_fit(linfit,np.log(samples)/np.log(2),Sqc_vary_n)
    n_gradients[0,i],n_offsets[0,i] = n_popt[0],n_popt[1]
    n_gradients[1,i],n_offsets[1,i] = np.sqrt(n_pcov[0,0]),np.sqrt(n_pcov[1,1])

    if i == 0 or i == thetas.shape[0]-1:
        continue
    axs[1].plot(samples,n_gradients[0,i]*np.log(samples)/np.log(2)+n_offsets[0,i],linestyle=':',color=cm.Oranges(0.05+i/11))

# save panel B to .csv
np.savetxt("Fig3_B.csv", np.column_stack(B_to_save), delimiter=",", header=B_header, comments="")

axs[1].set_xscale('log')
# axs[1].set_ylabel(r'$\overline{S^{\mathsf{QC}}_{\mathsf{m}}}(10)$',fontsize=14)
axs[1].set_xlabel(r'\# Training samples $n$',fontsize=14)
axs[1].set_xticks([1e6,1e7,1e8])
axs[1].yaxis.set_tick_params(labelleft=False)

# gradients plot
axs[3].errorbar(thetas/np.pi,-t_gradients[0],yerr=t_gradients[1], marker='o', markersize=markersize, markeredgewidth=markeredgewidth, capsize=capsize, linestyle='-', markerfacecolor='None',linewidth=linewidth, color='green')
axs[3].errorbar(thetas/np.pi,-n_gradients[0],yerr=n_gradients[1], marker='o', markersize=markersize, markeredgewidth=markeredgewidth, capsize=capsize, linestyle='-', markerfacecolor='None',linewidth=linewidth, color='indigo')

# save panel C to .csv
C_to_save = [thetas/np.pi,-t_gradients[0],t_gradients[1],-n_gradients[0],n_gradients[1]]
C_header = 'theta/pi, -dS/dlog_2(t), error, -dS/dlog_n(t), error'
np.savetxt("Fig3_C.csv", np.column_stack(C_to_save), delimiter=",", header=C_header, comments="")

axs[3].set_xticks([0.0,0.1,0.2,0.3,0.4,0.5])
axs[3].set_xlabel(r'$\theta/\pi$',fontsize=14)
axs[3].text(-0.22,0.0,r'$-\Delta \overline{S^{\mathsf{QC}}_{\mathsf{m}}} / \Delta \log_2 t$',rotation=90,color='green',fontsize=14)
axs[3].text(-0.22,0.03,r'$-\Delta \overline{S^{\mathsf{QC}}_{\mathsf{m}}} / \Delta \log_2 n$',rotation=90,color='indigo',fontsize=14)

# compare with gate-based model
axs[5].errorbar(thetas/np.pi,Sqc_final_mean,yerr=Sqc_final_error,label='Neural network',marker=markerS, markersize=markersize, markeredgewidth=markeredgewidth, capsize=capsize, markeredgecolor=cgpt,color=cgpt, markerfacecolor='None',linewidth=linewidth)
axs[5].set_xlabel(r'Measurement basis $\theta/\pi$',fontsize=14)

axs[5].set_xticks([0,0.1,0.2,0.3,0.4,0.5])
axs[5].set_yticks([0,0.5,1.0,1.5,2.0])
axs[5].set_ylim(-0.02,2.05)

# simulation data
eps_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
eps_index = 3

# QC ENTROPY (SIMULATION)
decode_S2d_values = torch.load("2d_allsamples/decode_alltheta_S_values_d=5.pt")/np.log(2)  # shape: (11, len([0.0,0.1,0.2,0.3,0.4,0.5]), 10**6)
# Calculate statistics for each dataset
decode_S2d_mean = decode_S2d_values.mean(dim=2)
decode_S2d_std = decode_S2d_values.std(dim=2) / decode_S2d_values.shape[-1]**0.5

axs[5].errorbar(thetas/np.pi, decode_S2d_mean[:, eps_index], yerr=decode_S2d_std[:, eps_index], label='Gate-based',
                    marker=markerS, markersize=markersize, markeredgewidth=markeredgewidth, capsize=capsize, markeredgecolor=csim,color=csim, markerfacecolor='None',linewidth=linewidth)

# save panel D to .csv
D_to_save = [thetas/np.pi,Sqc_final_mean,Sqc_final_error,decode_S2d_mean[:, eps_index],decode_S2d_std[:, eps_index]]
D_header = 'theta/pi, NN, error, GB, error'
np.savetxt("Fig3_D.csv", np.column_stack(D_to_save), delimiter=",", header=D_header, comments="")

axs[5].set_ylabel(r'$\overline{S^{\mathsf{QC}}_{\mathsf{m}}}$',fontsize=14)
axs[5].legend(frameon=False,loc='upper left',fontsize=10)

# add text
axs[0].text(0.04,0.05,r'$n=7.8 \times 10^7$',fontsize=12)
axs[1].text(1.2e6,0.05,r'$t=10$',fontsize=12)
axs[5].text(0.0032,0.05,r'$n=7.8 \times 10^7$',fontsize=12)
axs[5].text(0.0117,0.15,r'$t=20$',fontsize=12)

plt.tight_layout()
fig.subplots_adjust(wspace=0.1)
#plt.savefig('20261102_vN_figure_3.pdf',dpi=600)
plt.show()
