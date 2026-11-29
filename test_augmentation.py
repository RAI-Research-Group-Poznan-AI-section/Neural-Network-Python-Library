"""
Downloads MNIST, tests every method from augmentation.py and saves example images.

Usage:  python test_augmentation.py
Output: augmentation_examples/augmentation_examples.png (+ a separate file per method)
"""
import gzip
import os
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import augmentation as aug

DATA_DIR = "mnist_data"
OUT_DIR = "augmentation_examples"
MIRRORS = [
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
]
FILE = "t10k-images-idx3-ubyte.gz"
LABELS = "t10k-labels-idx1-ubyte.gz"


def download(name: str) -> str:
    """
    Downloads an MNIST file into the local data folder, unless it is already there.

    Parameters:
    name (str): The name of the file, e.g. "t10k-images-idx3-ubyte.gz".

    Returns:
    str: The path to the downloaded file.

    Raises:
    RuntimeError: If the file could not be downloaded from any of the mirrors.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, name)
    if os.path.exists(path):
        return path
    for mirror in MIRRORS:
        try:
            print(f"Downloading {mirror}{name} ...")
            urllib.request.urlretrieve(mirror + name, path)
            return path
        except Exception as e:
            print("  failed:", e)
    raise RuntimeError(f"Could not download {name}")


def load_mnist(n: int = 500):
    """
    Loads the first n images of the MNIST test set in the format used by the network.

    Parameters:
    n (int): The number of samples to load.

    Returns:
    list[tuple[np.ndarray, np.ndarray]]: A list of tuples (x, y), where 'x' is the image as a (784, 1) column vector
                                         with values in [0, 1] and 'y' is a one-hot label of shape (10, 1).
    """
    with gzip.open(download(FILE), "rb") as f:
        images = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784)
    with gzip.open(download(LABELS), "rb") as f:
        labels = np.frombuffer(f.read(), np.uint8, offset=8)
    data = []
    for img, lab in zip(images[:n], labels[:n]):
        x = (img.astype(np.float64) / 255.0).reshape(784, 1)
        y = np.zeros((10, 1))
        y[lab] = 1.0
        data.append((x, y))
    return data


def check(name, cond, results):
    """
    Records the result of a single check and prints it.

    Parameters:
    name (str): The description of the check.
    cond (bool): Whether the check passed.
    results (list): The list the tuple (name, passed) is appended to.
    """
    results.append((name, bool(cond)))
    print(f"  [{'OK' if cond else 'FAIL'}] {name}")


def main():
    """
    Runs all augmentation tests on MNIST samples and saves one example image per method.

    Returns:
    bool: True if all checks passed, False otherwise.
    """
    np.random.seed(0)
    data = load_mnist()
    print(f"Loaded {len(data)} images, shape x={data[0][0].shape}")
    results = []

    examples = {}
    for name, func in aug.AUGMENTATION_METHODS.items():
        print(f"\nMetoda: {name}")
        kwargs = {"img_shape": (28, 28)} if name in aug._NEEDS_IMG_SHAPE else {}
        changed = 0
        ok_shape = ok_range = ok_dtype = ok_pure = True
        for x, _ in data[:200]:
            x_copy = x.copy()
            out = func(x, **kwargs)
            ok_shape &= out.shape == x.shape
            ok_range &= out.min() >= 0.0 and out.max() <= 1.0
            ok_dtype &= out.dtype == x.dtype
            ok_pure &= np.array_equal(x, x_copy)
            changed += not np.array_equal(out, x)
        check(f"{name}: zachowuje kształt (784,1)", ok_shape, results)
        check(f"{name}: wartości w [0,1]", ok_range, results)
        check(f"{name}: zachowuje dtype", ok_dtype, results)
        check(f"{name}: nie modyfikuje oryginału", ok_pure, results)
        check(f"{name}: realnie zmienia obraz ({changed}/200)", changed > 150, results)

        idx = 3
        np.random.seed(1)
        examples[name] = (data[idx][0], func(data[idx][0], **kwargs))

    print("\nTesty semantyczne")
    x = data[0][0]
    img = x.reshape(28, 28)
    check("flip: dwukrotne odbicie = oryginał",
          np.array_equal(aug.flip_horizontal(aug.flip_horizontal(x)), x), results)
    check("flip_vertical: dwukrotne odbicie = oryginał",
          np.array_equal(aug.flip_vertical(aug.flip_vertical(x)), x), results)
    check("flip: pasuje do np.fliplr",
          np.array_equal(aug.flip_horizontal(x).reshape(28, 28), np.fliplr(img)), results)
    check("shift(max_shift=0) = oryginał",
          np.allclose(aug.shift_image(x, max_shift=0), x), results)
    check("rotate(max_angle=0) = oryginał",
          np.allclose(aug.rotate_image(x, max_angle=0), x), results)
    check("zoom(1,1) ≈ oryginał",
          np.allclose(aug.zoom_image(x, zoom_range=(1.0, 1.0)), x, atol=1e-6), results)
    check("brightness(1,1) = oryginał",
          np.allclose(aug.change_brightness(x, (1.0, 1.0)), x), results)
    check("brightness(0.5,0.5) = 0.5*x",
          np.allclose(aug.change_brightness(x, (0.5, 0.5)), 0.5 * x), results)
    check("noise(0) = oryginał", np.allclose(aug.add_noise(x, 0.0), x), results)
    check("shear(0) = oryginał", np.allclose(aug.shear_image(x, 0.0), x), results)
    check("erase: zeruje piksele (suma nie rośnie)",
          aug.random_erasing(x).sum() <= x.sum(), results)
    check("blur: zachowuje w przybliżeniu sumę jasności",
          abs(aug.blur_image(x).sum() - x.sum()) / x.sum() < 0.1, results)
    z_up = aug.zoom_image(x, (1.3, 1.3)).reshape(28, 28)
    z_down = aug.zoom_image(x, (0.6, 0.6)).reshape(28, 28)
    check("zoom>1 powiększa (więcej jasnych pikseli)", (z_up > 0.3).sum() > (img > 0.3).sum(), results)
    check("zoom<1 zmniejsza (mniej jasnych pikseli)", (z_down > 0.3).sum() < (img > 0.3).sum(), results)
    ok_zoom = all(aug.zoom_image(d[0], (0.5, 1.5)).shape == (784, 1) for d in data[:300])
    check("zoom: zawsze poprawny rozmiar dla szerokiego zakresu", ok_zoom, results)

    print("\naugment_dataset")
    small = data[:20]
    methods = ["noise", "rotate", "shift", "zoom", "brightness", "shear", "erase", "blur"]
    out = aug.augment_dataset(small, methods, copies_per_method=2, seed=42)
    check("rozmiar = n*(1+metody*kopie)", len(out) == 20 * (1 + len(methods) * 2), results)
    check("etykiety zachowane i niezależne (kopie)",
          all(np.argmax(o[1]) == np.argmax(small[i if i < 20 else (i - 20) // (len(methods) * 2)][1])
              for i, o in enumerate(out))
          and all(out[20][1] is not small[0][1] for _ in [0]),
          results)
    out2 = aug.augment_dataset(small, methods, 2, include_original=False)
    check("include_original=False", len(out2) == 20 * len(methods) * 2, results)
    a = aug.augment_dataset(small, ["rotate"], seed=7)
    b = aug.augment_dataset(small, ["rotate"], seed=7)
    check("seed daje powtarzalność", all(np.array_equal(p[0], q[0]) for p, q in zip(a, b)), results)
    p = aug.augment_dataset(small[:1], ["rotate"], method_params={"rotate": {"max_angle": 0}},
                            include_original=False)
    check("method_params działa", np.allclose(p[0][0], small[0][0]), results)
    try:
        aug.augment_dataset(small, ["nieistnieje"])
        check("nieznana metoda -> ValueError", False, results)
    except ValueError:
        check("nieznana metoda -> ValueError", True, results)

    os.makedirs(OUT_DIR, exist_ok=True)
    names = list(examples)
    cols = 4
    rows = int(np.ceil((len(names) + 1) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.3 * rows))
    axes = axes.ravel()
    axes[0].imshow(data[3][0].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("ORYGINAŁ")
    for ax, name in zip(axes[1:], names):
        orig, new = examples[name]
        ax.imshow(new.reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        ax.set_title(name)
        single = plt.figure(figsize=(6, 3))
        s1, s2 = single.subplots(1, 2)
        s1.imshow(orig.reshape(28, 28), cmap="gray", vmin=0, vmax=1); s1.set_title("oryginał")
        s2.imshow(new.reshape(28, 28), cmap="gray", vmin=0, vmax=1); s2.set_title(name)
        for s in (s1, s2):
            s.axis("off")
        single.savefig(os.path.join(OUT_DIR, f"{name}.png"), dpi=100)
        plt.close(single)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "augmentation_examples.png"), dpi=110)

    passed = sum(ok for _, ok in results)
    print(f"\nWYNIK: {passed}/{len(results)} testów zaliczonych")
    print(f"Obrazy zapisano w: {os.path.abspath(OUT_DIR)}")
    return passed == len(results)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
