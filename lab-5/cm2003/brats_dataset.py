"""
Data loading for the BraTS brain tumour segmentation challenge (Medical Segmentation Decathlon,
Task01_BrainTumour).

Loading and resampling a full 4-channel 3D MRI volume takes about a second, so doing it every time
we need a few slices makes training very slow. Instead, we preprocess every volume once with MONAI
(prepare_brats) and save it as a NumPy array. During training, BRATSSliceDataset reads these arrays
and returns their 2D slices.

On MAIA, the preprocessed data is already available in ~/shared/datasets/brats2d. On your own
computer, run `python prepare_data.py` once (it downloads about 7.6 GB and preprocesses it).
"""
import json
import os
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info

TASK = "Task01_BrainTumour"
MODALITIES = ["FLAIR", "T1w", "T1gd", "T2w"]  # the 4 input channels
LABEL_NAMES = {0: "background", 1: "edema", 2: "non-enhancing tumour", 3: "enhancing tumour"}

MAIA_DATA_DIR = os.path.expanduser("~/shared/datasets/brats2d")
LOCAL_DATA_DIR = "datasets/brats2d"


def default_data_dir():
    """The preprocessed data: the shared copy on MAIA if it exists, otherwise datasets/brats2d."""
    if os.path.isfile(os.path.join(MAIA_DATA_DIR, "split.json")):
        return MAIA_DATA_DIR
    return LOCAL_DATA_DIR


# ----------------------------------------------------------------------------------------------
# One-time preprocessing (used by prepare_data.py)
# ----------------------------------------------------------------------------------------------

def get_preprocessing_transform(spatial_size=(120, 120, 155)):
    """
    MONAI transforms applied once to every volume before it is saved.

    The BraTS volumes are 240x240x155 voxels of 1 mm. To keep training fast, we halve the in-plane
    resolution to 120x120 (you can change this when you run prepare_data.py). Each MRI sequence is
    normalized separately to zero mean and unit variance inside the brain (the non-zero voxels).
    """
    from monai.transforms import (
        Compose, EnsureChannelFirstd, LoadImaged, NormalizeIntensityd, Orientationd, Resized,
    )
    return Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS", labels=(("L", "R"), ("P", "A"), ("I", "S"))),
        Resized(keys=["image", "label"], spatial_size=spatial_size, mode=("trilinear", "nearest")),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
    ])


def _split(raw_root):
    """The same training/validation split (80/20, fixed seed) as monai.apps.DecathlonDataset."""
    import monai
    sections = {}
    for section in ("training", "validation"):
        ds = monai.apps.DecathlonDataset(root_dir=raw_root, task=TASK, section=section,
                                         transform=lambda x: x, download=False, cache_rate=0.0)
        sections[section] = ds.data
    return sections


def _preprocess_one(args):
    item, out_dir, spatial_size = args
    name = os.path.basename(item["image"]).replace(".nii.gz", "")
    image_path = os.path.join(out_dir, f"{name}_image.npy")
    label_path = os.path.join(out_dir, f"{name}_label.npy")
    if not (os.path.exists(image_path) and os.path.exists(label_path)):
        data = get_preprocessing_transform(spatial_size)(item)
        # Store with the slice axis first: image (slices, 4, H, W), label (slices, H, W)
        image = np.asarray(data["image"], dtype=np.float16).transpose(3, 0, 1, 2)
        label = np.asarray(data["label"], dtype=np.uint8)[0].transpose(2, 0, 1)
        np.save(image_path + ".tmp.npy", np.ascontiguousarray(image))
        np.save(label_path + ".tmp.npy", np.ascontiguousarray(label))
        os.replace(image_path + ".tmp.npy", image_path)
        os.replace(label_path + ".tmp.npy", label_path)
    label = np.load(label_path, mmap_mode="r")
    image = np.load(image_path, mmap_mode="r")
    # Slices that contain brain (used for training) and slices that contain tumour
    brain = [int(i) for i in np.flatnonzero(np.abs(image).reshape(len(image), -1).max(axis=1) > 0)]
    return name, {"num_slices": int(len(label)), "brain_slices": brain}


def prepare_brats(raw_root, out_dir, spatial_size=(120, 120, 155), num_workers=4):
    """
    Preprocess all labelled volumes of Task01_BrainTumour in raw_root/Task01_BrainTumour and save
    them as .npy files in out_dir, together with split.json (training/validation split).
    """
    from concurrent.futures import ProcessPoolExecutor
    from tqdm import tqdm

    os.makedirs(out_dir, exist_ok=True)
    split = _split(raw_root)
    items = [(item, out_dir, spatial_size) for section in split.values() for item in section]
    info = {}
    with ProcessPoolExecutor(max_workers=num_workers) as pool:
        for name, volume_info in tqdm(pool.map(_preprocess_one, items), total=len(items), desc="Preprocessing"):
            info[name] = volume_info
    result = {
        "spatial_size": list(spatial_size),
        "modalities": MODALITIES,
        "labels": LABEL_NAMES,
    }
    for section, section_items in split.items():
        names = [os.path.basename(item["image"]).replace(".nii.gz", "") for item in section_items]
        result[section] = [{"name": n, **info[n]} for n in names]
    with open(os.path.join(out_dir, "split.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(f"Saved {len(info)} volumes to {out_dir}")


def download_brats(root_dir):
    """Download and extract Task01_BrainTumour (about 7.6 GB) into root_dir, if not already there."""
    import hashlib
    import tarfile
    import urllib.request

    import monai

    if os.path.isdir(os.path.join(root_dir, TASK, "imagesTr")):
        return
    os.makedirs(root_dir, exist_ok=True)
    url = monai.apps.DecathlonDataset.resource[TASK]
    expected_md5 = monai.apps.DecathlonDataset.md5[TASK]
    tar_path = os.path.join(root_dir, f"{TASK}.tar")
    if not os.path.exists(tar_path):
        print(f"Downloading {url} (about 7.6 GB, this takes a while) ...")
        urllib.request.urlretrieve(url, tar_path + ".part")
        os.replace(tar_path + ".part", tar_path)
    print("Checking the download ...")
    md5 = hashlib.md5()
    with open(tar_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            md5.update(chunk)
    if md5.hexdigest() != expected_md5:
        os.remove(tar_path)
        raise RuntimeError(f"The download of {url} is corrupted, please run the script again.")
    print(f"Extracting {tar_path} ...")
    with tarfile.open(tar_path) as tar:
        if sys.version_info >= (3, 12):
            tar.extractall(root_dir, filter="data")
        else:
            tar.extractall(root_dir)
    os.remove(tar_path)


# ----------------------------------------------------------------------------------------------
# Datasets and data loaders used during training
# ----------------------------------------------------------------------------------------------

class BRATSSliceDataset(IterableDataset):
    """
    2D slices of the preprocessed BraTS volumes.

    Reading single slices from many different files is slow on network storage (such as the shared
    folder on MAIA), so the dataset reads whole volumes and shuffles their slices in a buffer: each
    data loader worker loads `buffer_volumes` volumes at a time, shuffles all their slices and
    yields them, then loads the next volumes. With shuffle=True, the order of the volumes is also
    random in every epoch.

    Each item is a dictionary with
      - "image": float tensor of shape (4, H, W), the 4 MRI sequences (FLAIR, T1w, T1gd, T2w)
      - "label": float tensor of shape (1, H, W), 1 for tumour (all tumour classes) and 0 elsewhere
      - "volume": index of the volume (patient) the slice comes from
      - "slice": index of the slice in that volume

    Args:
        data_dir (str): Directory with the preprocessed data (see default_data_dir).
        section (str): "training" or "validation".
        only_brain (bool): Only use slices that contain brain tissue. The slices at the top and the
            bottom of the volume are empty, so they are mostly useful for evaluation.
        transform (callable): Optional MONAI dictionary transform(s) applied to each slice, e.g. for
            data augmentation (keys "image" and "label").
        multiclass (bool): Keep the 4 classes (0-3) in the label instead of tumour/no tumour.
        shuffle (bool): Shuffle the volumes and the slices.
        buffer_volumes (int): Number of volumes whose slices are shuffled together (more gives
            better shuffling but uses more memory: about 20 MB per volume and worker).
    """

    def __init__(self, data_dir, section, only_brain=True, transform=None, multiclass=False,
                 shuffle=False, buffer_volumes=8):
        with open(os.path.join(data_dir, "split.json")) as f:
            split = json.load(f)
        self.data_dir = data_dir
        self.volumes = split[section]
        self.only_brain = only_brain
        self.transform = transform
        self.multiclass = multiclass
        self.shuffle = shuffle
        self.buffer_volumes = buffer_volumes if shuffle else 1

    def __len__(self):
        return sum(self._num_slices(v) for v in self.volumes)

    def _num_slices(self, volume):
        return len(volume["brain_slices"]) if self.only_brain else volume["num_slices"]

    def _slices(self, volume):
        return volume["brain_slices"] if self.only_brain else range(volume["num_slices"])

    def _load(self, v):
        name = self.volumes[v]["name"]
        image = np.load(os.path.join(self.data_dir, f"{name}_image.npy"))
        label = np.load(os.path.join(self.data_dir, f"{name}_label.npy"))
        return image, label

    def _sample(self, image, label, v, s):
        image = torch.from_numpy(image[s].astype(np.float32))
        label = torch.from_numpy(label[s].astype(np.int64))[None]
        if not self.multiclass:
            label = (label > 0).float()
        sample = {"image": image, "label": label}
        if self.transform is not None:
            sample = self.transform(sample)
            sample = {k: torch.as_tensor(x) for k, x in sample.items()}
        sample["volume"] = v
        sample["slice"] = s
        return sample

    def __iter__(self):
        # Split the volumes between the data loader workers
        worker = get_worker_info()
        indices = list(range(len(self.volumes)))
        if worker is not None:
            indices = indices[worker.id::worker.num_workers]
        # A different random seed in every epoch (and worker)
        seed = torch.initial_seed() if worker is not None else int(torch.randint(2**62, (1,)))
        rng = random.Random(seed)
        if self.shuffle:
            rng.shuffle(indices)
        for start in range(0, len(indices), self.buffer_volumes):
            buffer = {v: self._load(v) for v in indices[start:start + self.buffer_volumes]}
            items = [(v, s) for v in buffer for s in self._slices(self.volumes[v])]
            if self.shuffle:
                rng.shuffle(items)
            for v, s in items:
                yield self._sample(*buffer[v], v, s)


def get_brats_dataloader(data_dir, section, batch_size, num_workers=2, shuffle=False, transform=None,
                         only_brain=None, multiclass=False, buffer_volumes=8):
    """
    Creates a DataLoader of 2D BraTS slices.

    Args:
        data_dir (str): Directory with the preprocessed data (see default_data_dir()).
        section (str): "training" or "validation".
        batch_size (int): Number of slices per batch.
        num_workers (int): Number of worker processes for data loading.
        shuffle (bool): Whether to shuffle the slices (use True for training).
        transform (callable): Optional MONAI dictionary transforms (data augmentation), training only.
        only_brain (bool): Only use slices with brain tissue. Default: True for training, False for
            validation (so that whole volumes can be evaluated).
        multiclass (bool): Keep the 4 classes in the label (optional extension).
        buffer_volumes (int): Number of volumes whose slices are shuffled together.
    """
    if only_brain is None:
        only_brain = section == "training"
    dataset = BRATSSliceDataset(data_dir, section, only_brain=only_brain, transform=transform,
                                multiclass=multiclass, shuffle=shuffle, buffer_volumes=buffer_volumes)
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available())


def main():
    data_dir = default_data_dir()
    loader = get_brats_dataloader(data_dir, "training", batch_size=16, num_workers=0, shuffle=True)
    batch = next(iter(loader))
    print(f"{len(loader.dataset)} training slices from {len(loader.dataset.volumes)} volumes in {data_dir}")
    print("Batch image shape:", batch["image"].shape, "label shape:", batch["label"].shape)
    print("Unique label values:", torch.unique(batch["label"]))


if __name__ == "__main__":
    main()


# ----------------------------------------------------------------------------------------------
# Optional: 3D volumes (for the optional 3D part of the notebook)
# ----------------------------------------------------------------------------------------------

PATCH_SIZE_3D = (96, 96, 96)


class BRATSVolumeDataset(Dataset):
    """
    Whole preprocessed BraTS volumes for 3D models.

    Each item is a dictionary with "image" (4, H, W, D), "label" (1, H, W, D) (1 for tumour) and
    "volume" (the index of the volume). `transform` (MONAI dictionary transforms) is applied to
    each volume, e.g. random patches and data augmentation for training.
    """

    def __init__(self, data_dir, section, transform=None, multiclass=False):
        with open(os.path.join(data_dir, "split.json")) as f:
            self.volumes = json.load(f)[section]
        self.data_dir = data_dir
        self.transform = transform
        self.multiclass = multiclass

    def __len__(self):
        return len(self.volumes)

    def __getitem__(self, v):
        name = self.volumes[v]["name"]
        # The files are stored slice-first, (D, 4, H, W) and (D, H, W); MONAI expects (C, H, W, D)
        image = np.load(os.path.join(self.data_dir, f"{name}_image.npy")).transpose(1, 2, 3, 0)
        label = np.load(os.path.join(self.data_dir, f"{name}_label.npy")).transpose(1, 2, 0)[None]
        image = torch.from_numpy(image.astype(np.float32))
        label = torch.from_numpy(label.astype(np.int64))
        if not self.multiclass:
            label = (label > 0).float()
        sample = {"image": image, "label": label, "volume": v}
        if self.transform is not None:
            sample = self.transform(sample)
        return sample


def get_3d_train_transform(patch_size=PATCH_SIZE_3D, num_patches=2):
    """
    Random 3D patches for training, half of them centred on the tumour, with simple data
    augmentation (flips and intensity changes).
    """
    from monai.transforms import (
        Compose, RandCropByPosNegLabeld, RandFlipd, RandScaleIntensityd, RandShiftIntensityd,
        SpatialPadd,
    )
    return Compose([
        SpatialPadd(keys=["image", "label"], spatial_size=patch_size),
        RandCropByPosNegLabeld(keys=["image", "label"], label_key="label", spatial_size=patch_size,
                               pos=1, neg=1, num_samples=num_patches),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        RandScaleIntensityd(keys="image", factors=0.1, prob=0.5),
        RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
    ])


def get_brats_3d_dataloader(data_dir, section, batch_size=1, num_workers=2, transform=None,
                            patch_size=PATCH_SIZE_3D, num_patches=2):
    """
    Creates a DataLoader of 3D BraTS volumes (optional 3D part).

    For training, every volume gives `num_patches` random patches of `patch_size` (so a batch
    contains batch_size * num_patches patches), with the augmentation of get_3d_train_transform()
    unless you pass your own `transform`. For validation, it returns whole volumes (use
    batch_size=1 and evaluate_3d, which uses sliding window inference).
    """
    import monai

    train = section == "training"
    if train and transform is None:
        transform = get_3d_train_transform(patch_size, num_patches)
    dataset = BRATSVolumeDataset(data_dir, section, transform=transform)
    # monai.data.DataLoader puts the lists of patches from RandCropByPosNegLabeld into one batch
    return monai.data.DataLoader(dataset, batch_size=batch_size, shuffle=train, num_workers=num_workers,
                                 pin_memory=torch.cuda.is_available())
