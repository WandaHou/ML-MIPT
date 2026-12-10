#1d2d figure
import torch
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import rc,cm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
cmap = cm.jet

mpl.rcParams.update({
    "text.usetex": True,                      # Use LaTeX to render text
    "font.family": "serif",                   # Default to serif font
    "font.serif": ["Computer Modern Roman"],  # LaTeX default serif font
    "axes.unicode_minus": False,                # Fix for minus sign in math
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'axes.linewidth': 1.5
})

# ---------- One figure with 3 panels ----------
fig, axs = plt.subplots(1, 3, figsize=(11,4),sharex=True)
markerN,markerC = '_','o'
markersize=7
insetmarkersize=5
markeredgewidth=2
insetmarkeredgewidth=1
capsize=0
linewidth=1.3

thetas = np.arange(11)*0.05*np.pi
# ---------- Shared configs ----------
# Site-flip configurations for Negativity panel
site_flip_idx_list = [[], [22,23,24,25,26,27], [28,29,30,31,32,33]]
labels = ["no flip", "flip row 5", "flip row 6"]
colors = ['#B01212','orange','#00F1FF']

# Checkpoint/epoch to plot
checkpoint, epoch = 19, 19

# Theta values
theta_values = torch.linspace(0, torch.pi/2, 11)

# ---------- Helper for train-counts panels ----------
def load_counts(ignore_sites, m):
    """Load results and aggregate train counts per-m for each available theta."""
    duplicate_results = torch.load(
        f'flip_ignore_sites/duplicate_analysis_results_ignore_sites={ignore_sites}.pt',
        weights_only=True
    )
    thetas = torch.linspace(0, 0.5, 11)

    valid_thetas = [i for i in range(len(thetas)) if i in duplicate_results]
    if not valid_thetas:
        raise RuntimeError(f"No valid theta indices for ignore_sites={ignore_sites}.")

    theta_vals = [float(thetas[i].item() if hasattr(thetas[i], "item") else thetas[i])
                  for i in valid_thetas]

    train_counts_per_m = {m_val: [] for m_val in m}

    for theta_idx in valid_thetas:
        data = duplicate_results[theta_idx]
        train_duplicate_counts = data['train_duplicate_counts']
        train_total_shots = int(data['train_shape'][0])

        if 1 in m:  # compute singletons if needed
            total_dup_samples = int(train_duplicate_counts.sum().item()) if len(train_duplicate_counts) > 0 else 0
            num_single = train_total_shots - total_dup_samples

        for m_val in m:
            if m_val == 1:
                train_counts_per_m[m_val].append(num_single)
            else:
                if len(train_duplicate_counts) > 0:
                    train_counts_per_m[m_val].append(int((train_duplicate_counts == m_val).sum().item()))
                else:
                    train_counts_per_m[m_val].append(0)

    return theta_vals, train_counts_per_m

# -------- Panel configs for train-counts --------
ignore_sites_A = []                      # Full system
m_A = [2,3,4,5,6]

ignore_sites_B = [28,29,30,31,32]        # Ignore the farthest row
m_B = [2,3,4,5,6,7,8,9,10,11,12]

theta_A, train_A = load_counts(ignore_sites_A, m_A)
theta_B, train_B = load_counts(ignore_sites_B, m_B)

# Panel 1: Negativity vs θ (all site-flip configs overlaid)
A_to_save = [thetas/np.pi]
A_header = 'theta/pi, Nqc no flip, error, Nqc flip row 5, error, Nqc flip row 6, error'
for idx, site_flip_idx in enumerate(site_flip_idx_list):
    Neg_means, Neg_stds = [], []
    for theta in range(0, 11):
        Neg_test = torch.load(
            f"flip_ignore_sites/neg_theta={theta}_checkpoint={checkpoint}_epoch={epoch}_site_flip={site_flip_idx}.pt",
            map_location=torch.device('cpu')
        )
        mean = Neg_test.mean().item()
        std = ((Neg_test**2).mean() - mean**2).sqrt().item() / (Neg_test.numel()**0.5)
        Neg_means.append(mean)
        Neg_stds.append(std)
    axs[0].errorbar(thetas/np.pi, Neg_means, yerr=Neg_stds, marker=markerN, capsize=capsize, linewidth=linewidth, label=labels[idx], color=colors[idx])
    A_to_save.append(np.array(Neg_means))
    A_to_save.append(np.array(Neg_stds))
np.savetxt("Fig11_A.csv", np.column_stack(A_to_save), delimiter=",", header=A_header, comments="")


axs[0].set_xlabel(r"Measurement basis $\theta/\pi$",fontsize=14)
axs[0].set_ylabel(r'Negativity bound $\overline{N^{\mathsf{Q}\mathsf{C}}_{\mathsf{m}}}$',fontsize=14)
#ax.grid(True, alpha=0.3)
axs[0].legend(loc='upper right', ncol=1, frameon=False)

# Panel 2: Train counts — Full system
B_to_save = [thetas/np.pi]
B_header = 'theta/pi'
for m_val in m_A:
    axs[1].plot(thetas/np.pi, train_A[m_val], marker=markerC, markerfacecolor='None', linewidth=linewidth, label=m_val, color=cmap(1-m_val/12.1))
    B_header += ', repeats'+str(m_val)
    B_to_save.append(train_A[m_val])
np.savetxt("Fig11_B.csv", np.column_stack(B_to_save), delimiter=",", header=B_header, comments="")

axs[1].set_xlabel(r"Measurement basis $\theta/\pi$",fontsize=14)
axs[1].set_ylabel(r"$\# \, \mathsf{m}$ repeated $k$ times in training",fontsize=14)
axs[1].set_title(r"$\mathsf{m} =$ full set of outcomes")
axs[1].set_yscale("symlog", linthresh=1)
axs[1].set_xticks([0,0.1,0.2,0.3,0.4,0.5])
#axs[1].grid(True, alpha=0.3)
#axs[1].legend(loc="upper left", bbox_to_anchor=(1,1), ncol=1, frameon=True,title=r'$k$')

# Panel 3: Train counts — Ignore farthest row
C_to_save = [thetas/np.pi]
C_header = 'theta/pi'
for m_val in m_B:
    axs[2].plot(theta_B, train_B[m_val], marker=markerC, markerfacecolor='None', linewidth=linewidth, label=m_val, color=cmap(1-m_val/12.001))
    C_header += ', repeats'+str(m_val)
    C_to_save.append(train_B[m_val])
np.savetxt("Fig11_C.csv", np.column_stack(C_to_save), delimiter=",", header=C_header, comments="")

axs[2].set_xlabel(r"Measurement basis $\theta/\pi$",fontsize=14)
axs[2].set_ylabel(r"$\# \, \mathsf{m}'$ repeated $k$ times in training",fontsize=14)
axs[2].set_title(r"$\mathsf{m}' =$ outcomes excluding row 6")
axs[2].set_yscale("symlog", linthresh=1)
#ax.grid(True, alpha=0.3)
axs[2].legend(loc="upper left", bbox_to_anchor=(1,1), ncol=1, frameon=False,title='$k$')
axs[2].set_xticks([0,0.1,0.2,0.3,0.4,0.5])

axs[0].set_xlim(-0.03,0.53)
axs[0].plot([-0.03,0.53],[0,0],color='grey',linestyle=':',zorder=-1)

plt.tight_layout()
#plt.savefig('20250904_negativity_sensitivity.pdf',dpi=600,transparent=True)
plt.show()
