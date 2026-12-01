"""How stable are bones across checkpoints of one run?

Reads <work_dir>/videos/<prefix><epoch>/labels.npz written by split_bones_by_motion.py.
The fg Gaussian set is fixed after densify/cull stops, so the same index is the same
Gaussian in every checkpoint and labels can be compared directly (on Gaussians that are
opaque and visible in both). Reports per pair of epochs:
  ARI  adjusted Rand index of the two labelings (1 = identical partition, 0 = chance)
  matched  fraction of points whose bone has a counterpart (IoU >= 0.5) in the other epoch
Usage: python scripts/bone_stability.py --work-dir outputs/yoga2_ours
"""

import os.path as osp
from dataclasses import dataclass

import numpy as np
import tyro
from sklearn.metrics import adjusted_rand_score


@dataclass
class Args:
    work_dir: str
    prefix: str = "unify_epoch_"
    epochs: tuple[int, ...] = (150, 200, 250, 300, 350, 400, 450, 500)


def load(a, e):
    z = np.load(osp.join(a.work_dir, "videos", f"{a.prefix}{e:04d}", "labels.npz"))
    return dict(zip(z["opaque_idx"].tolist(), z["opaque_labels"].tolist()))


def compare(la, lb):
    common = sorted(set(la) & set(lb))
    x = np.array([la[i] for i in common])
    y = np.array([lb[i] for i in common])
    ari = adjusted_rand_score(x, y)
    matched = 0
    for b in np.unique(x):
        mb = x == b
        best = max(((mb & (y == c)).sum() / (mb | (y == c)).sum()) for c in np.unique(y[mb]))
        if best >= 0.5:
            matched += mb.sum()
    return len(common), ari, matched / len(common)


def main(a: Args):
    labs = {e: load(a, e) for e in a.epochs}
    print(f"{'epochs':>12} {'common pts':>10} {'ARI':>6} {'matched':>8}")
    for e0, e1 in zip(a.epochs[:-1], a.epochs[1:]):
        n, ari, m = compare(labs[e0], labs[e1])
        print(f"{e0:>5} -> {e1:<5} {n:>10} {ari:6.2f} {m:8.0%}")
    last = a.epochs[-1]
    print(f"\nagainst epoch {last}:")
    for e in a.epochs[:-1]:
        n, ari, m = compare(labs[e], labs[last])
        print(f"{e:>5} vs {last:<5} {n:>10} {ari:6.2f} {m:8.0%}")


if __name__ == "__main__":
    main(tyro.cli(Args))
