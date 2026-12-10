import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import cm,rc

mpl.rcParams.update({
    "text.usetex": True,                      # Use LaTeX to render text
    "font.family": "serif",                   # Default to serif font
    "font.serif": ["Computer Modern Roman"],  # LaTeX default serif font
    "axes.unicode_minus": False,                # Fix for minus sign in math
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'axes.linewidth': 1.5
})

cmaps = [cm.Blues,cm.Greens,cm.Oranges,cm.Reds]

# only plot a subset of the theta values
thetas = np.array([0.15,0.25,0.35])
# vary training data fraction
fractions = np.array([0.015625,0.03125,0.0625,0.125,0.25,0.5,1.0])

fig,axs = plt.subplots(1,2,sharey=True)
fig.set_size_inches(12,4)

csv_header = 't (epochs), Sqc for theta/pi=0.15, Sqc for theta/pi=0.25, Sqc for theta/pi=0.35'
for j in range(1,fractions.shape[0]):
    fraction = fractions[j]
    to_save_as_csv = [np.arange(1,11)]
    for i in range(thetas.shape[0]):
        theta = thetas[i]


        filename = 'vary_samples/20260707_sqc_versus_epoch_theta'+str(theta)[:4]+'_frac'+str(fraction)+'.npy'
        try:
            D = np.load(filename)
        except FileNotFoundError:
            print(theta,fraction)
            continue

        epochs = D[0]
        sqc = D[1]/np.log(2)

        print(fraction,theta,sqc[0])
        axs[0].errorbar(epochs[:10],sqc[:10],linestyle='None',marker='o',mfc='None',mec=cmaps[i](0.2+0.8*fraction-0.01))
        axs[1].errorbar(epochs[:10]*fractions[j],sqc[:10],linestyle='None',marker='o',mfc='None',mec=cmaps[i](0.2+0.8*fraction-0.01))

        #add to list for .csv
        to_save_as_csv.append(sqc[:10])
    np.savetxt('Fig10_Nsample_fraction='+str(fraction)+'.csv', np.column_stack(to_save_as_csv), delimiter=",", header=csv_header, comments="")


axs[0].set_xlabel(r'Training time $t$ (epochs)',fontsize=14)
axs[1].set_xlabel(r'$t \times (n/n_{\rm{max}})$',fontsize=14)
axs[0].set_ylabel(r'Entropy upper bound $\overline{S^{\mathsf{QC}}_{\mathsf{m}}}$',fontsize=14)
axs[0].set_xscale('log')
axs[1].set_xscale('log')
axs[0].set_ylim(0.45,2.05)

plt.tight_layout()
plt.savefig('20261209_computational_time_collapse.pdf',dpi=600)
plt.show()
