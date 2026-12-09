# CM2003 Lab 5: Brain Tumour Segmentation Challenge

In this lab you will train and tune your own segmentation model for brain tumours in MRI, using
the BraTS data from the [Medical Segmentation Decathlon](http://medicaldecathlon.com/)
(Task01_BrainTumour). Follow the instructions in `BRATSChallenge.ipynb`.

This lab is a preparation for the project: we care more about a good training and evaluation
practice and a clear code structure than about the best possible score.

## Setting up the environment and the data

The scans are preprocessed once into 2D-ready arrays (see `cm2003/brats_dataset.py`), which
makes training much faster than loading the 3D scans every time.

### Option 1: On MAIA

Your MAIA workspace already has the **`DL_labs_GPU`** environment, and the preprocessed data is in
the shared folder `~/shared/datasets/brats2d`, so there is nothing to install or download. Clone
your repository in a JupyterLab terminal (*File > New > Terminal*), open `BRATSChallenge.ipynb` and
select the kernel **DL_labs_GPU** (*Kernel > Change Kernel...*).

### Option 2: On your own computer with conda

Install [Miniforge](https://github.com/conda-forge/miniforge) (or use an existing
Anaconda/Miniconda), go to the repository folder in a terminal and run `./setup.sh` (macOS / Linux).
It creates the environment, registers the Jupyter kernel **CM2003 Lab 5** and downloads and
preprocesses the data. On Windows, run the same steps by hand in the *Miniforge Prompt*:
```bash
conda env create -f environment.yml
conda activate cm2003-lab5
python -m ipykernel install --user --name=cm2003-lab5 --display-name "CM2003 Lab 5"
python prepare_data.py
```

### Option 3: On your own computer with uv

```bash
uv venv --python 3.13
uv pip install -r requirements.txt
uv run python -m ipykernel install --user --name=cm2003-lab5 --display-name "CM2003 Lab 5"
uv run python prepare_data.py
```

### Data size and download time (own computer only)

`prepare_data.py` takes a while, so start it well before you want to work on the lab:

- **Download:** the data is a single 7.6 GB file from the Medical Segmentation Decathlon. Depending
  on your internet connection this takes from about 15 minutes to more than an hour.
- **Preprocessing:** about 10-20 minutes with 4 processes.
- **Disk space:** about 17 GB free while it runs (the download, the extracted scans and the
  preprocessed data); about 9 GB afterwards, once you delete the original scans in
  `datasets/Task01_BrainTumour`.

On MAIA none of this is needed: the preprocessed data is already in the shared folder.

## GPU memory and computing time

| | GPU memory | Time per epoch (MAIA) |
|---|---|---|
| 2D U-Net from the example (batch of 32 slices, 120x120) | about 1 GB | about 1 minute |
| Optional 3D U-Net (2 patches of 96x96x96 per batch) | less than 1 GB | about 1-2 minutes |

The MAIA GPUs have 8 GB (GTX 1070), 11 GB (GTX 1080 Ti, RTX 2080 Ti) or 10 GB (RTX 3080), so you
can make the 2D model and batch size considerably larger before you run out of GPU memory. Your MAIA
workspace also has 8 GB of RAM (for Python, the data loader workers and everything else you run).

Training on a CPU is very slow, so we recommend MAIA or a computer with an NVIDIA GPU.

## Code structure

- `BRATSChallenge.ipynb`: instructions and the example training.
- `cm2003/`: our code (data loading, model, training loop, evaluation). You can change it, but
  we recommend that you put your own code in `student_code/` and import it in the notebook.
- `prepare_data.py`: downloads and preprocesses the data (not needed on MAIA).

## Submission

Submit your code and a short report of your approach and results on GitHub.
