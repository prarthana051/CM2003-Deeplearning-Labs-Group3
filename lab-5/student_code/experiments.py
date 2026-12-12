import json
import os

import monai
import torch

from student_code.model import count_parameters, get_attention_unet
from student_code.train import train_new


def get_loss(name="bce"):
    if name == "bce":
        return torch.nn.BCEWithLogitsLoss()
    if name == "dice":
        return monai.losses.DiceLoss(sigmoid=True)
    if name == "dicece":
        return monai.losses.DiceCELoss(sigmoid=True)
    raise ValueError(f"Unknown loss name: {name}")


def run_experiment(run_name, train_loader, val_loader, device, loss="dicece",
                   epochs=10, amp=True, checkpoint_dir="checkpoints"):
  
    save_dir = os.path.join(checkpoint_dir, run_name)
    os.makedirs(save_dir, exist_ok=True)

    net = get_attention_unet()                              
    loss_fn = get_loss(loss)                               
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)       

    config = dict(run_name=run_name, model="AttentionUnet", loss=loss, optimizer="adam",
                  lr=1e-3, epochs=epochs, parameters=count_parameters(net))
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(f"=== {run_name}: {config}")

    net, history = train_new(net, train_loader, loss_fn, opt, device, epochs, save_dir,
                             val_loader=val_loader, amp=amp)
    with open(os.path.join(save_dir, "history.json"), "w") as f:
        json.dump(history, f)
    return net, history