from monai.transforms import RandFlipd, RandRotated, RandScaleIntensityd, Compose, RandShiftIntensityd

def get_train_transform():
    return Compose([
        RandFlipd(keys=["image", "label"], prob=0.6, spatial_axis=0),
        RandScaleIntensityd(keys="image", factors=0.1, prob=0.5),
        RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
        RandRotated(keys=["image", "label"], range_x=0.1, prob=0.4, mode=("bilinear", "nearest"))  
        ])
