import matplotlib.pyplot as plt
import json
import os

def plot_results(results, labels=None, title=None):
    """
    Plot the loss curves and validation dice of one or more training runs.

    Args:
        results: the history dictionary returned by student_code.train.train_new, or a list of them
            to compare several runs in the same plots.
        labels: a name for each run (used in the legend)
        title: an optional title for the figure.
    """
    if isinstance(results, dict):
        results = [results]
    if labels is None:
        labels = [f'Run {i + 1}' for i in range(len(results))] if len(results) > 1 else ['']

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))
    for i, (res, label) in enumerate(zip(results, labels)):
        color = f'C{i}'
        prefix = f'{label} ' if label else ''
        epochs = range(1, len(res['train_loss']) + 1)
        ax_loss.plot(epochs, res['train_loss'], color=color, label=f'{prefix}train')
        val_epochs = range(1, len(res['val_loss']) + 1)
        ax_loss.plot(val_epochs, res['val_loss'], color=color, linestyle='--', label=f'{prefix}val')
        ax_acc.plot(val_epochs, res['val_dice'], color=color, label=f'{prefix}val' if prefix else 'Validation')

    ax_loss.set_xlabel('Epoch')
    ax_loss.set_ylabel('Loss')
    ax_loss.legend()
    ax_acc.set_xlabel('Epoch')
    ax_acc.set_ylabel('Validation Dice')
    ax_acc.legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    plt.show()

def load_history(run_name, checkpoint_dir="checkpoints"):
    with open(os.path.join(checkpoint_dir, run_name, "history.json")) as f:
        return json.load(f)