import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import AttentionUnet


class PadToMultiple(nn.Module):

    def __init__(self, net, multiple=16):
        super().__init__()
        self.net = net
        self.multiple = multiple

    def forward(self, x):
        h, w = x.shape[-2:]
        ph = (-h) % self.multiple
        pw = (-w) % self.multiple
        x = F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))
        y = self.net(x)
        return y[..., ph // 2:ph // 2 + h, pw // 2:pw // 2 + w]


def get_attention_unet(in_channels=4, out_channels=1, channels=(32, 64, 128, 256), dropout=0.0):

    strides = (2,) * (len(channels) - 1)
    net = AttentionUnet(spatial_dims=2, in_channels=in_channels, out_channels=out_channels,
                        channels=channels, strides=strides, dropout=dropout)
    return PadToMultiple(net, multiple=2 ** len(strides))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)