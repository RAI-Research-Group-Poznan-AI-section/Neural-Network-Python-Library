"""
Example: MNIST (test set) -> load_data -> augmentation -> network.

Checks that load_data is compatible with MNIST. load_data expects a folder with grayscale
pictures and a file with labels, so the script exports the MNIST test set to that format
and then loads it with the standard function.
"""
import gzip
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import augmentation as aug
import main_class as nn                 
from test_augmentation import download, FILE, LABELS

N_SAMPLES = 200
EXPORT_DIR = "mnist_test_export"
PICTURES_DIR = os.path.join(EXPORT_DIR, "pictures")
LABELS_PATH = os.path.join(EXPORT_DIR, "labels.csv")


def export_mnist_test(n: int = N_SAMPLES) -> None:
    """
    Exports the first n images of the MNIST test set as PNG files together with a labels.csv file.
    The MNIST archive is downloaded first if it is not available locally.

    Parameters:
    n (int): The number of images to export (at most 10000).

    Returns:
    None: The pictures are saved in PICTURES_DIR and the labels in LABELS_PATH.
    """
    with gzip.open(download(FILE), "rb") as f:
        images = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
    with gzip.open(download(LABELS), "rb") as f:
        labels = np.frombuffer(f.read(), np.uint8, offset=8)

    os.makedirs(PICTURES_DIR, exist_ok=True)
    for i in range(n):
        Image.fromarray(images[i], mode="L").save(os.path.join(PICTURES_DIR, f"{i:05d}.png"))
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        f.write("label\n" + "\n".join(str(int(l)) for l in labels[:n]) + "\n")


def save_examples(data, sample_index: int = 3, out_dir: str = "augmentation_examples_load_data") -> None:
    """
    Applies every augmentation method once to a single sample and saves the original and
    all results as one image grid. Also checks the shape, the value range and that the image changed.

    Parameters:
    data (list[tuple[np.ndarray, np.ndarray]]): The samples loaded with load_data.
    sample_index (int): The index of the sample to augment.
    out_dir (str): The folder the image is saved to.

    Returns:
    None: The image is saved as augmentation_examples.png in out_dir.
    """
    os.makedirs(out_dir, exist_ok=True)
    x, y = data[sample_index]
    names = list(aug.AUGMENTATION_METHODS)
    cols = 4
    rows = int(np.ceil((len(names) + 1) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.3 * rows))
    axes = axes.ravel()
    for ax in axes:
        ax.axis("off")
    axes[0].imshow(x.reshape(28, 28), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"ORIGINAL (digit {int(np.argmax(y))})")
    np.random.seed(1)
    for ax, name in zip(axes[1:], names):
        kwargs = {"img_shape": (28, 28)} if name in aug._NEEDS_IMG_SHAPE else {}
        out = aug.AUGMENTATION_METHODS[name](x, **kwargs)
        assert out.shape == x.shape and 0.0 <= out.min() and out.max() <= 1.0
        assert not np.array_equal(out, x), name
        ax.imshow(out.reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        ax.set_title(name)
    fig.tight_layout()
    path = os.path.join(out_dir, "augmentation_examples.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"Saved examples (one per method): {os.path.abspath(path)}")


def main():
    """
    Runs the whole pipeline: export of MNIST, load_data, augmentation and a pass through the network.

    Returns:
    None
    """
    export_mnist_test()

    data = nn.load_data(PICTURES_DIR, LABELS_PATH)
    x, y = data[0]
    print(f"Loaded {len(data)} samples; x: {x.shape} [{x.min():.2f}, {x.max():.2f}], y: {y.shape}")
    assert len(data) == N_SAMPLES and x.shape == (784, 1) and y.shape == (10, 1)
    assert 0.0 <= x.min() and x.max() <= 1.0 and y.sum() == 1.0

    methods = ["noise", "rotate", "shift", "zoom", "brightness", "shear", "erase", "blur"]
    augmented = aug.augment_dataset(data, methods, copies_per_method=1, seed=0)
    print(f"After augmentation: {len(augmented)} samples (expected {len(data) * (1 + len(methods))})")
    assert len(augmented) == len(data) * (1 + len(methods))
    assert all(a.shape == (784, 1) and b.shape == (10, 1) for a, b in augmented)

    save_examples(data)

    network = nn.polska_gurom([784, 30, 10])
    print("feedforward on an augmented sample:", network.feedforward(augmented[-1][0]).shape)
    network.update_mini_batch(augmented[:10], 3.0)
    correct = network.result_test_data(data)
    print(f"Untrained network on the test data: {correct}/{len(data)} (random ~10%)")
    print("OK: load_data, augmentation and the network are compatible.")


if __name__ == "__main__":
    main()
