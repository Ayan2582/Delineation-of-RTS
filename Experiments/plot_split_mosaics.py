"""Figure of the grouped train / val / test split: one stitched terrain group per split.

Val is one grouped CV fold (default fold 0, as in data_split_grouped_fold0), train is the other
four folds, test is the held-out local test set.

Chips are placed with the same 8x8 patch hashes as make_grouped_split.py; the offset of each
pair is the majority vote over its shared patches. Every chip of a group lands in one bucket,
so each panel is drawn in that bucket's colour.

    python plot_split_mosaics.py                    # -> figures/dataset_split.png
    python plot_split_mosaics.py --rank 1           # second-largest group per split instead
    python plot_split_mosaics.py --val_fold 2       # another fold as val
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from numpy.lib.stride_tricks import sliding_window_view
from pycocotools import mask as mask_utils

ROOT = Path(__file__).resolve().parents[1] / "competition_release"
HERE = Path(__file__).resolve().parent
PATCH = 8
COLORS = {"train": "#1971C2", "val": "#2F9E44", "test": "#E8590C"}
LABELS = {"train": "Train", "val": "Validation", "test": "Test (held out)"}
RTS = "#FFD43B"


def load(cid: int):
    with np.load(ROOT / "train/images" / f"train_{cid:06d}.npz") as z:
        return z["image"]


def hashes(img: np.ndarray, bands, min_std, w):
    x = img[..., bands].astype(np.float64).transpose(2, 0, 1)
    p = sliding_window_view(x, (PATCH, PATCH), axis=(1, 2))
    h = np.einsum("chwij,cij->hw", p, w)
    keep = np.isfinite(h) & (np.nan_to_num(p.std(axis=(0, 3, 4))) > min_std)
    ys, xs = np.nonzero(keep)
    return h[keep], ys, xs


def offsets(chips: list[int], imgs: dict, min_votes: int = 20) -> dict[tuple[int, int], tuple[int, int]]:
    """(a, b) -> origin of b in a's frame, by majority vote over identical patches."""
    rng = np.random.default_rng(0)
    votes = defaultdict(Counter)
    for bands, min_std in (([0, 1, 2], 2.0), ([5], 0.5)):
        w = rng.random((len(bands), PATCH, PATCH))
        table = defaultdict(list)
        for c in chips:
            h, ys, xs = hashes(imgs[c], bands, min_std, w)
            for hv, y, x in zip(h.tolist(), ys.tolist(), xs.tolist()):
                table[hv].append((c, y, x))
        for hits in table.values():
            if len(hits) < 2 or len(hits) > 12:      # repeated texture: skip
                continue
            for i, (a, ya, xa) in enumerate(hits):
                for b, yb, xb in hits[i + 1:]:
                    if a != b:
                        votes[(a, b)][(ya - yb, xa - xb)] += 1
    out = {}
    for (a, b), cnt in votes.items():
        (dy, dx), n = cnt.most_common(1)[0]
        if n >= min_votes:
            out[(a, b)] = (dy, dx)
            out[(b, a)] = (-dy, -dx)
    return out


def place(chips, off):
    nbr = defaultdict(list)
    for (a, b) in off:
        nbr[a].append(b)
    root = max(chips, key=lambda c: len(nbr[c]))
    pos, q = {root: (0, 0)}, deque([root])
    while q:
        a = q.popleft()
        for b in nbr[a]:
            if b not in pos:
                pos[b] = (pos[a][0] + off[(a, b)][0], pos[a][1] + off[(a, b)][1])
                q.append(b)
    return pos


def mosaic(chips, imgs, masks):
    pos = place(chips, offsets(chips, imgs))
    y0 = min(p[0] for p in pos.values())
    x0 = min(p[1] for p in pos.values())
    pos = {c: (y - y0, x - x0) for c, (y, x) in pos.items()}
    H = max(pos[c][0] + imgs[c].shape[0] for c in pos)
    W = max(pos[c][1] + imgs[c].shape[1] for c in pos)
    rgb = np.full((H, W, 3), np.nan, np.float32)
    fg = np.zeros((H, W), bool)
    for c, (y, x) in pos.items():
        h, w = imgs[c].shape[:2]
        tile = imgs[c][..., :3]
        view = rgb[y:y + h, x:x + w]
        np.copyto(view, tile, where=np.isnan(view) & np.isfinite(tile))
        fg[y:y + h, x:x + w] |= masks[c]
    lo, hi = np.nanpercentile(rgb, [1, 99])
    img = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)
    img[np.isnan(rgb).any(-1)] = 1.0                       # gaps and no-data -> white
    rects = [(pos[c][1], pos[c][0], imgs[c].shape[1], imgs[c].shape[0]) for c in pos]
    return img, fg, rects, len(chips) - len(pos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=str(HERE / "splits/grouped_folds.json"))
    ap.add_argument("--rank", type=int, default=0, help="0 = largest fully stitched group of each bucket")
    ap.add_argument("--out", default=str(HERE / "figures/dataset_split.png"))
    ap.add_argument("--val_fold", type=int, default=0)
    args = ap.parse_args()

    sp = json.loads(Path(args.split).read_text())
    val = sp["val_ids"][args.val_fold]
    train = sorted(c for k, v in enumerate(sp["val_ids"]) if k != args.val_fold for c in v)
    bucket_ids = {"train": train, "val": val, "test": sp["test_ids"]}
    where = {c: b for b, ids in bucket_ids.items() for c in ids}
    coco = json.loads((ROOT / "train/annotations/instances_train.json").read_text())
    anns = defaultdict(list)
    for a in coco["annotations"]:
        anns[a["image_id"]].append(a)
    n_inst = {b: sum(len(anns[c]) for c in ids) for b, ids in bucket_ids.items()}
    groups = defaultdict(list)
    for g in sp["groups"]:
        groups[where[g[0]]].append(g)

    fig = plt.figure(figsize=(18, 8), facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.13], hspace=0.22, wspace=0.06,
                          left=0.02, right=0.98, top=0.80, bottom=0.04)
    fig.suptitle("Grouped split: overlapping chips are stitched into terrain groups, "
                 "and each whole group goes to one split", fontsize=17, weight="bold", y=0.99)

    for k, b in enumerate(bucket_ids):
        ok = 0
        for g in sorted(groups[b], key=len, reverse=True):     # largest group that stitches fully
            imgs = {c: load(c) for c in g}
            masks = {}
            for c in g:
                m = np.zeros(imgs[c].shape[:2], bool)
                for a in anns[c]:
                    m |= mask_utils.decode(a["segmentation"]).astype(bool)
                masks[c] = m
            img, fg, rects, missing = mosaic(g, imgs, masks)
            if missing == 0:
                ok += 1
                if ok > args.rank:
                    break

        ax = fig.add_subplot(gs[0, k])
        ax.imshow(img, interpolation="nearest")
        if fg.any():
            ax.contour(fg, levels=[0.5], colors=RTS, linewidths=1.3)
        for x, y, w, h in rects:
            ax.add_patch(Rectangle((x - .5, y - .5), w, h, fill=False, ec=COLORS[b], lw=1.0, alpha=.9))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(COLORS[b]); s.set_linewidth(4)
        note = f" ({missing} unplaced)" if missing else ""
        ax.set_title(f"{LABELS[b]}: {len(bucket_ids[b])} chips · {len(groups[b])} groups · "
                     f"{n_inst[b]} RTS\nshown: one group of {len(g)} chips{note}",
                     fontsize=12, color=COLORS[b], weight="bold")

    # bottom: chip share of each bucket
    bx = fig.add_subplot(gs[1, :])
    left, total = 0, sum(len(v) for v in bucket_ids.values())
    for b, ids in bucket_ids.items():
        n = len(ids)
        bx.barh(0, n, left=left, color=COLORS[b], edgecolor="white", lw=2)
        bx.text(left + n / 2, 0, f"{LABELS[b].split(' (')[0]}: {n} chips ({100 * n / total:.0f}%)",
                ha="center", va="center", color="white", fontsize=13, weight="bold")
        left += n
    bx.set_xlim(0, total); bx.axis("off")
    bx.set_title(f"All {total} labelled chips, {len(sp['groups'])} terrain groups. "
                 "No terrain group appears in more than one split; "
                 "test is never used for training or checkpoint selection.", fontsize=12)

    handles = [Patch(fc="none", ec=COLORS[b], lw=2.5, label=LABELS[b]) for b in bucket_ids]
    handles += [Line2D([], [], color=RTS, lw=2, label="RTS label outline"),
                Patch(fc="white", ec="0.6", label="no imagery")]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=12,
               bbox_to_anchor=(0.5, 0.935), handlelength=1.6)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print("->", out)


if __name__ == "__main__":
    main()
