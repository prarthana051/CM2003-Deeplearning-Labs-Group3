from collections import defaultdict

import torch


def evaluate(model, data_loader, device, threshold=0.5, verbose=True):
    """
    Evaluate a binary (tumour / no tumour) segmentation model with the Dice score per volume.

    The model segments the 2D slices, but what matters clinically is the segmentation of the whole
    tumour of each patient. We therefore add up the true positives, false positives and false
    negatives over all slices of each volume and compute one Dice score per volume (patient). The
    result is the mean over the volumes. Use a validation loader that contains all slices of each
    volume (the default for get_brats_dataloader(..., "validation", ...)).

    Args:
        model (nn.Module): Model that outputs one logit per pixel, shape (B, 1, H, W).
        data_loader (DataLoader): Loader whose batches contain "image", "label" and "volume".
        device (torch.device): Device to run the model on.
        threshold (float): Probability threshold for a pixel to count as tumour.
        verbose (bool): Print the result.

    Returns:
        dict with "dice" (mean over volumes) and "dice_per_volume" (list).
    """
    model.eval()
    model.to(device)
    counts = defaultdict(lambda: torch.zeros(3, dtype=torch.float64))  # TP, FP, FN per volume

    with torch.no_grad():
        for batch in data_loader:
            inputs, labels = batch["image"].to(device), batch["label"].to(device)
            preds = torch.sigmoid(model(inputs)) > threshold
            labels = labels > 0.5
            tp = (preds & labels).flatten(1).sum(1)
            fp = (preds & ~labels).flatten(1).sum(1)
            fn = (~preds & labels).flatten(1).sum(1)
            for v, t, p, n in zip(batch["volume"].tolist(), tp.cpu(), fp.cpu(), fn.cpu()):
                counts[v] += torch.stack([t, p, n]).double()

    dice_per_volume = []
    for tp, fp, fn in counts.values():
        if tp + fp + fn > 0:  # volumes without tumour and without predicted tumour are skipped
            dice_per_volume.append((2 * tp / (2 * tp + fp + fn)).item())
    dice = sum(dice_per_volume) / len(dice_per_volume) if dice_per_volume else float("nan")
    if verbose:
        print(f"Mean Dice per volume: {dice:.4f} ({len(dice_per_volume)} volumes)")
    return {"dice": dice, "dice_per_volume": dice_per_volume}


def evaluate_3d(model, data_loader, device, roi_size=(96, 96, 96), threshold=0.5, verbose=True, amp=False):
    """
    Evaluate a 3D binary segmentation model with the Dice score per volume (optional 3D part).

    Each validation volume is segmented with sliding window inference: the model is applied to
    overlapping patches of roi_size that cover the whole volume, and the predictions are combined.

    Args:
        model (nn.Module): 3D model that outputs one logit per voxel, shape (B, 1, H, W, D).
        data_loader (DataLoader): Loader of whole volumes (get_brats_3d_dataloader(..., "validation")).
        device (torch.device): Device to run the model on.
        roi_size (tuple): Patch size for the sliding window (use the training patch size).
        threshold (float): Probability threshold for a voxel to count as tumour.
        verbose (bool): Print the result.
        amp (bool): Use mixed precision (CUDA only), which is faster and uses less memory.

    Returns:
        dict with "dice" (mean over volumes) and "dice_per_volume" (list).
    """
    from monai.inferers import sliding_window_inference

    model.eval()
    model.to(device)
    dice_per_volume = []
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=amp and device.type == "cuda"):
        for batch in data_loader:
            inputs, labels = batch["image"].to(device), batch["label"].to(device)
            logits = sliding_window_inference(inputs, roi_size=roi_size, sw_batch_size=2, predictor=model, overlap=0.25)
            preds = torch.sigmoid(logits.float()) > threshold
            labels = labels > 0.5
            tp = (preds & labels).flatten(1).sum(1).double()
            fp = (preds & ~labels).flatten(1).sum(1).double()
            fn = (~preds & labels).flatten(1).sum(1).double()
            for t, p, n in zip(tp, fp, fn):
                if t + p + n > 0:
                    dice_per_volume.append((2 * t / (2 * t + p + n)).item())
    dice = sum(dice_per_volume) / len(dice_per_volume) if dice_per_volume else float("nan")
    if verbose:
        print(f"Mean Dice per volume (3D): {dice:.4f} ({len(dice_per_volume)} volumes)")
    return {"dice": dice, "dice_per_volume": dice_per_volume}
