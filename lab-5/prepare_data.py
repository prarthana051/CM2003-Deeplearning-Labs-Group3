"""
Downloads the BraTS data (Medical Segmentation Decathlon, Task01_BrainTumour, about 7.6 GB) and
preprocesses it for the lab. You only need to run this once:

    python prepare_data.py

On MAIA you do not need to run it: the preprocessed data is already in ~/shared/datasets/brats2d
and the notebook uses it automatically.

The preprocessed data (about 10 GB at the default size) is saved in datasets/brats2d. Use --size
to change the in-plane image size (default 120x120; the original images are 240x240), e.g.
`python prepare_data.py --size 160 --out-dir datasets/brats2d_160`.
"""
import argparse
import os

from cm2003.brats_dataset import MAIA_DATA_DIR, download_brats, prepare_brats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default="datasets", help="where to download the original data")
    parser.add_argument("--out-dir", default="datasets/brats2d", help="where to save the preprocessed data")
    parser.add_argument("--size", type=int, default=120, help="in-plane image size (default 120)")
    parser.add_argument("--workers", type=int, default=4, help="number of parallel processes")
    args = parser.parse_args()

    if os.path.isfile(os.path.join(MAIA_DATA_DIR, "split.json")) and args.size == 120:
        print(f"The preprocessed data is already available in {MAIA_DATA_DIR}; nothing to do.")
        return

    download_brats(args.raw_dir)
    prepare_brats(args.raw_dir, args.out_dir, spatial_size=(args.size, args.size, 155), num_workers=args.workers)
    print(f"You can now delete {os.path.join(args.raw_dir, 'Task01_BrainTumour')} to save space "
          "(or keep it to preprocess again with another --size).")


if __name__ == "__main__":
    main()
