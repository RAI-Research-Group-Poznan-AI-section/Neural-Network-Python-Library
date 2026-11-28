"""Przykład: MNIST (zbiór testowy) -> load_data -> augmentacja -> sieć.

Sprawdza kompatybilność load_data z MNIST. load_data oczekuje folderu z obrazami
(grayscale) i pliku z etykietami, więc skrypt eksportuje zbiór testowy MNIST do takiego
formatu (bez zmieniania load_data), a potem wczytuje go standardową funkcją.
"""
import gzip
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import augmentation as aug
import main_class as nn                     # load_data jest w main_class (używa data_management)
from test_augmentation import download, FILE, LABELS

N_SAMPLES = 200
EXPORT_DIR = "mnist_test_export"
PICTURES_DIR = os.path.join(EXPORT_DIR, "pictures")
LABELS_PATH = os.path.join(EXPORT_DIR, "labels.csv")


def export_mnist_test(n: int = N_SAMPLES) -> None:
    """Zapisuje n pierwszych obrazów zbioru testowego MNIST jako PNG + labels.csv."""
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
    axes[0].set_title(f"ORYGINAŁ (cyfra {int(np.argmax(y))})")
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
    print(f"Zapisano przykłady (po jednym na funkcję): {os.path.abspath(path)}")


def main():
    export_mnist_test()

    # 1) wczytanie przez load_data
    data = nn.load_data(PICTURES_DIR, LABELS_PATH)
    x, y = data[0]
    print(f"Wczytano {len(data)} próbek; x: {x.shape} [{x.min():.2f}, {x.max():.2f}], y: {y.shape}")
    assert len(data) == N_SAMPLES and x.shape == (784, 1) and y.shape == (10, 1)
    assert 0.0 <= x.min() and x.max() <= 1.0 and y.sum() == 1.0

    # 2) augmentacja
    methods = ["noise", "rotate", "shift", "zoom", "brightness", "shear", "erase", "blur"]
    augmented = aug.augment_dataset(data, methods, copies_per_method=1, seed=0)
    print(f"Po augmentacji: {len(augmented)} próbek (oczekiwano {len(data) * (1 + len(methods))})")
    assert len(augmented) == len(data) * (1 + len(methods))
    assert all(a.shape == (784, 1) and b.shape == (10, 1) for a, b in augmented)

    # 3) przepuszczenie przez sieć (kompatybilność wymiarów z feedforward/backprop)
    save_examples(data)

    network = nn.polska_gurom([784, 30, 10])
    print("feedforward na zaugmentowanej próbce:", network.feedforward(augmented[-1][0]).shape)
    network.update_mini_batch(augmented[:10], 3.0)
    correct = network.result_test_data(data)
    print(f"Sieć nieuczona na danych testowych: {correct}/{len(data)} (losowo ~10%)")
    print("OK: load_data + augmentation + sieć są ze sobą kompatybilne.")


if __name__ == "__main__":
    main()
