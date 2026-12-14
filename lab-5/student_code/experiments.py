import json
import os

import monai
import torch

from student_code.model import count_parameters, get_attention_unet
from student_code.train import train_new

def load_history(run_name, checkpoint_dir="checkpoints"):
    with open(os.path.join(checkpoint_dir, run_name, "history.json")) as f:
        return json.load(f)

def get_loss(name="bce"):
    if name == "bce":
        return torch.nn.BCEWithLogitsLoss()
    if name == "dice":
        return monai.losses.DiceLoss(sigmoid=True)
    if name == "dicece":
        return monai.losses.DiceCELoss(sigmoid=True)
    raise ValueError(f"Unknown loss name: {name}")

def get_optimizer(model, name, lr=1e-3, weight_decay=0.0):
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer name: {name}")

def get_scheduler(optimizer, name, epochs, gamma=0.8):
    if name is None:
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if name == "exponential":
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
    raise ValueError(f"Unknown scheduler name: {name}")

def run_experiment(run_name, train_loader, val_loader, device, loss="dicece", dropout=0.0,
                   channels=(32, 64, 128, 256), optimizer="adam", lr=1e-3,
                   weight_decay=0.0, scheduler=None, epochs=10, amp=True, checkpoint_dir="checkpoints"):

    save_dir = os.path.join(checkpoint_dir, run_name)
    os.makedirs(save_dir, exist_ok=True)

    net = get_attention_unet(channels=channels, dropout=dropout)
    loss_fn = get_loss(loss)
    opt = get_optimizer(net, optimizer, lr=lr, weight_decay=weight_decay)
    sched = get_scheduler(opt, scheduler, epochs)

    config = dict(run_name=run_name, model="AttentionUnet", loss=loss, dropout=dropout,
                  channels=list(channels), optimizer=optimizer, lr=lr, weight_decay=weight_decay,
                  scheduler=scheduler, epochs=epochs, batch_size=train_loader.batch_size,
                  parameters=count_parameters(net))
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(f"=== {run_name}: {config}")

    net, history = train_new(net, train_loader, loss_fn, opt, device, epochs, save_dir,
                             val_loader=val_loader, scheduler=sched, amp=amp)
    with open(os.path.join(save_dir, "history.json"), "w") as f:
        json.dump(history, f)
    return net, history