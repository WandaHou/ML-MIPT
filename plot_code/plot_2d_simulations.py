# plot negativity from simulation
import torch
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import rc,cm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
cmap = cm.Blues

mpl.rcParams.update({
    "text.usetex": True,                      # Use LaTeX to render text
    "font.family": "serif",                   # Default to serif font
    "font.serif": ["Computer Modern Roman"],  # LaTeX default serif font
    "axes.unicode_minus": False,                # Fix for minus sign in math
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'axes.linewidth': 1.5
})

cgpt,cpost,csim,cmps = '#B01212','green','#6A80C5','orange'
markerN,markerI,markerS = '_','_','_'
markersize=7
insetmarkersize=5
markeredgewidth=2
insetmarkeredgewidth=1
capsize=0
linewidth=1
Nsamples = 1e6

fig,axs = plt.subplots(1,2,sharex=True,sharey=True)
fig.set_size_inches(12,4)

# ---------- Helpers ----------
def load_y(fname):
    """Load a .pt tensor and return mean over dim=1 as a 1D numpy array."""
    t = torch.load(f"simulation/{fname}", map_location="cpu")
    y,yerr = t.mean(dim=1),np.sqrt(t.var(dim=1)/Nsamples)
    D = np.zeros((2,11))
    D[0]=y.detach().cpu().numpy()
    D[1]=yerr.detach().cpu().numpy()
    return D

# theta in [0, 0.5], 11 points
thetas = torch.linspace(0, 0.5, 11).tolist()

# Negativity versus system linear dimension, probes at corners
Ls = np.array([6,8,10,12])
NLs = np.zeros((Ls.shape[0],2,11))
NLs[0]  = load_y("ndata_6.pt")
NLs[1]  = load_y("ndata_8.pt")
NLs[2] = load_y("ndata_10.pt")
NLs[3] = load_y("ndata_12.pt")

# Negativity in 6x6 array, various probe separations
ds = np.array([3,4,5])
Nds = np.zeros((ds.shape[0],2,11))
Nds[0] = load_y("ndata_6_d=3.pt")
Nds[1] = load_y("ndata_6_d=4.pt")
Nds[2] = load_y("ndata_6.pt")

for i in range(Ls.shape[0]):
    axs[0].errorbar(thetas,NLs[i,0],yerr=NLs[i,1],label=Ls[i],marker='o',markerfacecolor='None',markeredgecolor=cm.Blues((i+1)/Ls.shape[0]),color=cm.Blues((i+1)/Ls.shape[0]))
axs[0].set_xlim(-0.02,0.52)
axs[0].legend(frameon=False,title=r'$L$',fontsize=12,title_fontsize=14)

for i in range(ds.shape[0]):
    axs[1].errorbar(thetas,Nds[i,0],yerr=Nds[i,1],label=ds[i],marker='o',markerfacecolor='None',markeredgecolor=cm.Reds((i+1)/Ls.shape[0]),color=cm.Reds((i+1)/Ls.shape[0]))
axs[1].set_xlim(-0.02,0.52)
axs[1].legend(frameon=False,title=r'$d$',fontsize=12,title_fontsize=14)

axs[0].set_xlabel(r"Measurement basis $\theta/\pi$",fontsize=14)
axs[1].set_xlabel(r"Measurement basis $\theta/\pi$",fontsize=14)
axs[0].set_ylabel(r"Negativity",fontsize=14)
axs[1].set_ylabel(r"nothing",color='None')

plt.tight_layout()
plt.savefig('20250904_negativity_simulation.pdf',dpi=600,transparent=True)
plt.show()
