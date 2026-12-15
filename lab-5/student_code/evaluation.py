from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from monai.metrics import compute_hausdorff_distance


@torch.no_grad()
def evaluate_volumes(model, data_loader, device, threshold=0.5):

    model.eval()
    model.to(device)
    preds = defaultdict(dict)  
    labels = defaultdict(dict) 
    examples = {}             

    for batch in data_loader:
        inputs = batch["image"].to(device)
        pred = (torch.sigmoid(model(inputs)) > threshold).cpu().numpy()[:, 0]
        label = (batch["label"] > 0.5).numpy()[:, 0]
        for i, (v, s) in enumerate(zip(batch["volume"].tolist(), batch["slice"].tolist())):
            preds[v][s] = pred[i]
            labels[v][s] = label[i]
            area = label[i].sum()
            if v not in examples or area > examples[v]["area"]:
                examples[v] = {"area": area, "slice": s, "image": batch["image"][i, 0].numpy(),
                               "label": label[i], "pred": pred[i]}

    rows = []
    for v in sorted(preds):
        slices = sorted(preds[v])
        p = np.stack([preds[v][s] for s in slices], axis=-1)  
        t = np.stack([labels[v][s] for s in slices], axis=-1)
        tp = np.logical_and(p, t).sum()
        fp = np.logical_and(p, ~t).sum()
        fn = np.logical_and(~p, t).sum()
        tn = p.size - tp - fp - fn
        if t.sum() == 0 and p.sum() == 0:
            continue 
        dice = 2 * tp / (2 * tp + fp + fn)
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        if t.sum() > 0 and p.sum() > 0:
            hd95 = compute_hausdorff_distance(torch.from_numpy(p)[None, None].float(),
                                              torch.from_numpy(t)[None, None].float(),
                                              include_background=True, percentile=95).item()
        else:
            hd95 = float("nan") 
        rows.append({"volume": v, "dice": dice, "precision": precision, "recall": recall,
                     "hd95": hd95, "tumour_voxels": int(t.sum()),
                     "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)})

    results = pd.DataFrame(rows).set_index("volume")
    return results, examples


def summarize(results):
    return results[["dice", "precision", "recall", "hd95"]].agg(["mean", "std", "median", "min", "max"]).round(4)


def plot_worst_cases(results, examples, n=3):

    worst = results.sort_values("dice").head(n)
    fig, axes = plt.subplots(n, 3, figsize=(10, 3.3 * n), squeeze=False)
    for row, (v, r) in enumerate(worst.iterrows()):
        ex = examples[v]
        axes[row, 0].imshow(ex["image"].T, cmap="gray", origin="lower")
        axes[row, 0].set_title(f"Volume {v}, slice {ex['slice']} (FLAIR)")
        axes[row, 1].imshow(ex["label"].T, cmap="gray", origin="lower")
        axes[row, 1].set_title(f"True tumour ({r['tumour_voxels']} voxels)")
        axes[row, 2].imshow(ex["pred"].T, cmap="gray", origin="lower")
        axes[row, 2].set_title(f"Prediction: Dice {r['dice']:.2f}, HD95 {r['hd95']:.1f}")
        for ax in axes[row]:
            ax.axis("off")
    fig.tight_layout()
    plt.show()


def plot_metric_distributions(results):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [3, 1]})
    ax1.boxplot([results["dice"], results["precision"], results["recall"]])
    ax1.set_xticks([1, 2, 3], ["Dice", "Precision", "Recall"])
    ax1.set_ylabel("Score per volume")
    ax2.boxplot(results["hd95"].dropna())
    ax2.set_xticks([1], ["HD95"])
    ax2.set_ylabel("Voxels")
    fig.tight_layout()
    plt.show()


def plot_confusion_matrix(results):

    tp, fp, fn, tn = (int(results[c].sum()) for c in ["tp", "fp", "fn", "tn"])
    cm = np.array([[tn, fp], [fn, tp]])
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    names = ["No tumour", "Tumour"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, data, title, fmt in [(axes[0], cm, "Number of voxels", "{:,}"),
                                 (axes[1], cm_norm, "Normalised per true class", "{:.3f}")]:
        ax.imshow(data, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, fmt.format(data[i, j]), ha="center", va="center",
                        color="white" if data[i, j] > data.max() / 2 else "black")
        ax.set_xticks([0, 1], names)
        ax.set_yticks([0, 1], names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title)
    fig.tight_layout()
    plt.show()
    return cm