import csv
import os
import time

import torch
from tqdm import tqdm

from cm2003.evaluation import evaluate
from cm2003.train import CSVLogger

def train_new(model, train_loader, loss_fn, optimizer, device, epochs, save_dir, val_loader=None,
          load_path=None, scheduler=None, overfit_batch=False, callback=None, amp=False,
          evaluate_fn=evaluate):
    """
    Train the model, validate it after every epoch and save checkpoints.

    Args:
        model (nn.Module): The neural network model.
        train_loader (DataLoader): DataLoader for the training data.
        loss_fn (callable): Loss function, called as loss_fn(logits, labels) with tensors of shape
            (B, C, H, W) and (B, 1, H, W), e.g. torch.nn.BCEWithLogitsLoss() or
            monai.losses.DiceCELoss(sigmoid=True).
        optimizer (torch.optim.Optimizer): Optimizer for updating model parameters.
        device (torch.device): Device to run the training on.
        epochs (int): Number of epochs to train for.
        save_dir (str): Directory for this run (use one directory per experiment): the checkpoints
            last.pth (after every epoch) and best.pth (best validation Dice), and log.csv with the
            training loss, validation Dice and learning rate per epoch.
        val_loader (DataLoader): Optional DataLoader for the validation data (see evaluate()).
        load_path (str, optional): Checkpoint to resume training from.
        scheduler: Optional learning rate scheduler, stepped once per epoch.
        overfit_batch (bool): If True, train on a single batch, to check that the model can fit it
            (debugging).
        callback (callable): Optional function called after every epoch with a dictionary of the
            epoch's metrics (epoch, train_loss, lr, val_dice, time_s), e.g. to log them to Weights &
            Biases with callback=run.log.
        amp (bool): Use mixed precision (CUDA only): faster on GPUs with tensor cores (RTX) and
            uses less GPU memory.
        evaluate_fn (callable): Function that evaluates the model on val_loader and returns a dict
            with "dice": evaluate (2D slices) or evaluate_3d (3D volumes).

    Returns:
        The model (with the weights of the best validation epoch if val_loader is given) and a
        history dictionary with the training loss and validation metrics per epoch.
    """
    os.makedirs(save_dir, exist_ok=True)
    logger = CSVLogger(os.path.join(save_dir, "log.csv"))
    use_amp = amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model.to(device)
    start_epoch, best_dice = 0, -1.0
    history = {"train_loss": [], "val_loss": [], "val_dice": []}

    if load_path:
        checkpoint = torch.load(load_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint.get("epoch", 0)
        best_dice = checkpoint.get("best_dice", -1.0)

    if overfit_batch:
        batch = next(iter(train_loader))
        inputs, labels = batch["image"].to(device), batch["label"].to(device)
        model.train()
        for step in range(epochs):
            optimizer.zero_grad()
            loss = loss_fn(model(inputs), labels)
            loss.backward()
            optimizer.step()
            print(f"Step {step + 1}/{epochs}, loss on the single batch: {loss.item():.4f}")
        return model, history

    for epoch in range(start_epoch, start_epoch + epochs):
        start = time.time()
        model.train()
        epoch_loss, num_batches = 0.0, 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}", leave=False):
            inputs, labels = batch["image"].to(device), batch["label"].to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = loss_fn(model(inputs), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()
            num_batches += 1
        epoch_loss /= num_batches
        lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()
        history["train_loss"].append(epoch_loss)
        message = f"Epoch {epoch + 1}/{start_epoch + epochs}: train loss {epoch_loss:.4f}"
        row = {"epoch": epoch + 1, "train_loss": epoch_loss, "lr": lr}

        checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "epoch": epoch + 1, "best_dice": best_dice}
        if val_loader is not None:
            model.eval()
            val_loss, num_val_batches=0.0, 0
            with torch.no_grad():
                for batch in val_loader:
                    inputs, labels=batch["image"].to(device), batch["label"].to(device)
                    with torch.autocast(device_type="cuda", enabled=use_amp):
                        loss=loss_fn(model(inputs), labels)
                    val_loss+=loss.item()
                    num_val_batches+=1
            val_loss /= num_val_batches
            history["val_loss"].append(val_loss)
            row["val_loss"] = val_loss
            message += f", val loss {val_loss:.4f}"
            dice = evaluate_fn(model, val_loader, device, verbose=False)["dice"]
            history["val_dice"].append(dice)
            message += f", val Dice {dice:.4f}"
            row["val_dice"] = dice
            if dice > best_dice:
                best_dice = checkpoint["best_dice"] = dice
                torch.save(checkpoint, os.path.join(save_dir, "best.pth"))
                message += " (best)"
        torch.save(checkpoint, os.path.join(save_dir, "last.pth"))
        row["time_s"] = round(time.time() - start, 1)
        logger.log(row)
        if callback is not None:
            callback(row)
        print(message + f" [{row['time_s']:.0f}s]")

    if val_loader is not None and os.path.exists(os.path.join(save_dir, "best.pth")):
        best = torch.load(os.path.join(save_dir, "best.pth"), map_location=device, weights_only=True)
        model.load_state_dict(best["model"])
        print(f"Loaded the weights of the best epoch ({best['epoch']}, val Dice {best['best_dice']:.4f})")
    return model, history
