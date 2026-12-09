from monai.networks.nets import UNet
from monai.networks.layers import Norm

def get_unet_model(in_channels=4, out_channels=1):
    """
    Create and return a simple 2D UNET model using MONAI.

    Args:
        in_channels (int): Number of input channels. Default is 4, one for each MRI sequence
            (FLAIR, T1w, T1gd, T2w).
        out_channels (int): Number of output channels: 1 for binary (tumour / no tumour)
            segmentation with a sigmoid, or more for multi-class segmentation.
    
    Returns:
        monai.networks.nets.UNet: The UNET model.
    """
    model = UNet(
        spatial_dims=2,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=(32, 64, 128, 256),
        strides=(2, 2, 2),
        num_res_units=2,
        norm=Norm.BATCH,
    )
    
    return model


def get_unet3d_model(in_channels=4, out_channels=1):
    """
    A 3D U-Net from MONAI for the optional 3D part. It works on patches whose size is divisible by
    16 (e.g. 96x96x96). Instance normalization works better than batch normalization for the
    small batches that fit on the GPU in 3D.
    """
    return UNet(
        spatial_dims=3,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
        norm=Norm.INSTANCE,
    )
