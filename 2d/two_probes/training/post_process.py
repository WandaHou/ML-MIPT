"""
Scripted version of post_process_d=3,4,5.ipynb — turns the RAW two-probe
measurement data (zip of theta{idx}/loop{i}/theta={idx}_(b1,b2).pt) into the
training tensors all_prepseq / all_shadow_state / all_rhoS for one theta.

Faithful to the notebook:
  * 24 ancilla=physical equality post-selection cuts (error mitigation)
  * 34 bulk "prep" measurement sites (probe sites removed, d-dependent)
  * shadow_state / rhoS built from the 2 probe outcomes + their measurement basis
  * per-loop shuffle seeded by the loop index

Differences (speed/convenience only, results identical):
  * reads each raw .pt straight from the zip (no 73 GB unzip to disk)
  * does the per-file tensor algebra on GPU, accumulates on CPU (755 GB RAM)

Usage (in the dev container):
  python3 post_process.py --zip data_zips/d5_theta0.zip --theta 0 --d 5 \
      --out data/theta0
"""
import os
import io
import zipfile
import argparse

import torch

dtype = torch.complex128

PAULI = torch.tensor([[[1, 0], [0, 1]], [[0, 1], [1, 0]],
                      [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=dtype)
BASIS = torch.linalg.eig(PAULI)[1][1:].mT          # (3, 2, 2) — X,Y,Z eigenvectors

# 24 (ancilla, physical) pairs — keep shots where the two readouts agree
ANC_PHY = [(0, 7), (1, 8), (2, 9), (3, 10), (4, 11), (5, 12),
           (54, 47), (55, 48), (56, 49), (57, 50), (58, 51), (59, 52),
           (6, 7), (14, 15), (22, 23), (30, 31), (38, 39), (46, 47),
           (13, 12), (21, 20), (29, 28), (37, 36), (45, 44), (53, 52)]

PREP_IDX_BASE = [7, 8, 9, 10, 11, 12,
                 15, 16, 17, 18, 19, 20,
                 23, 24, 25, 26, 27, 28,
                 31, 32, 33, 34, 35, 36,
                 39, 40, 41, 42, 43, 44,
                 47, 48, 49, 50, 51, 52]            # 36 sites; 2 probes removed -> 34

PROBE = {6: [7, 12], 5: [7, 11], 4: [8, 11], 3: [8, 10]}


def process_file(m, i, j, d, dev, basis):
    """m: (S,60) int64 on dev. Returns (prep int64, shadow c128, rhoS c128) for basis (i,j)."""
    msk = torch.ones(m.shape[0], dtype=torch.bool, device=dev)
    for anc, phy in ANC_PHY:
        msk &= (m[:, anc] == m[:, phy])
    m = m[msk]                                       # post-selected shots

    probe_idx = PROBE[d]
    prep_idx = [p for p in PREP_IDX_BASE if p not in probe_idx]
    prep = m[:, prep_idx].to(torch.int64)            # (k, 34)
    probe = torch.stack([m[:, probe_idx[0]], m[:, probe_idx[1]]], 1).to(torch.int64)  # (k,2)

    s0 = basis[i][probe[:, 0]]                        # (k,2) eigenvector picked by outcome
    s1 = basis[j][probe[:, 1]]
    shadow = torch.vmap(torch.kron)(s0, s1)          # (k,4)

    Imat = torch.eye(2, dtype=dtype, device=dev)
    r0 = 3 * torch.einsum('ka,kb->kab', s0, s0.conj()) - Imat   # 3|s><s| - I
    r1 = 3 * torch.einsum('ka,kb->kab', s1, s1.conj()) - Imat
    rhoS = torch.vmap(torch.kron)(r0, r1)            # (k,4,4)
    return prep.cpu(), shadow.cpu(), rhoS.cpu()


def shuffle(*tensors, seed):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(tensors[0].shape[0], generator=g)
    return tuple(t[idx] for t in tensors)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="path to d{d}/theta{idx} raw zip")
    ap.add_argument("--theta", type=int, required=True)
    ap.add_argument("--d", type=int, default=5)
    ap.add_argument("--out", required=True, help="output dir, e.g. data/theta0")
    ap.add_argument("--loops", type=int, default=17)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)
    basis = BASIS.to(dev)
    ti = a.theta

    z = zipfile.ZipFile(a.zip)
    names = set(z.namelist())

    all_prep, all_shadow, all_rhoS = [], [], []
    kept_total = raw_total = 0
    for loop in range(a.loops):
        loop_prep, loop_shadow, loop_rhoS = [], [], []
        for i in range(3):
            for j in range(3):
                name = f"theta{ti}/loop{loop}/theta={ti}_({i},{j}).pt"
                if name not in names:
                    raise FileNotFoundError(f"{name} not in zip")
                m = torch.load(io.BytesIO(z.read(name)), weights_only=False).to(dev)
                raw_total += m.shape[0]
                prep, shadow, rhoS = process_file(m, i, j, a.d, dev, basis)
                kept_total += prep.shape[0]
                loop_prep.append(prep); loop_shadow.append(shadow); loop_rhoS.append(rhoS)
        lp = torch.cat(loop_prep); ls = torch.cat(loop_shadow); lr = torch.cat(loop_rhoS)
        lp, ls, lr = shuffle(lp, ls, lr, seed=loop)     # per-loop shuffle (faithful)
        all_prep.append(lp); all_shadow.append(ls); all_rhoS.append(lr)
        print(f"loop {loop:2d}: kept {lp.shape[0]:>9,} / {9_000_000:,}  "
              f"({lp.shape[0]/9_000_000:.3f})", flush=True)

    all_prep = torch.cat(all_prep)
    all_shadow = torch.cat(all_shadow)
    all_rhoS = torch.cat(all_rhoS)
    torch.save(all_prep, f"{a.out}/all_prepseq_theta={ti}.pt")
    torch.save(all_shadow, f"{a.out}/all_shadow_state_theta={ti}.pt")
    torch.save(all_rhoS, f"{a.out}/all_rhoS_theta={ti}.pt")

    print(f"\ntheta={ti} d={a.d}: raw {raw_total:,} -> kept {kept_total:,} "
          f"(post-select {kept_total/raw_total:.3f})")
    print(f"  all_prepseq      {tuple(all_prep.shape)}  {all_prep.dtype}")
    print(f"  all_shadow_state {tuple(all_shadow.shape)}  {all_shadow.dtype}")
    print(f"  all_rhoS         {tuple(all_rhoS.shape)}  {all_rhoS.dtype}")
    print(f"  saved to {a.out}/")


if __name__ == "__main__":
    main()
