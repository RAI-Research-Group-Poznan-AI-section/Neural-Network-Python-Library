import numpy as np
from scipy.ndimage import rotate, shift, zoom, affine_transform, gaussian_filter


def _to_2d(x: np.ndarray, img_shape: tuple[int, int]) -> np.ndarray:
    if x.size != img_shape[0] * img_shape[1]:
        raise ValueError(
            f"Rozmiar wejścia ({x.size}) nie zgadza się z img_shape={img_shape}"
        )
    return x.reshape(img_shape)


def _to_original_shape(img_2d: np.ndarray, original_shape: tuple, dtype=None) -> np.ndarray:
    out = img_2d.reshape(original_shape)
    return out.astype(dtype) if dtype is not None else out


def add_noise(x: np.ndarray, noise_level: float = 0.1) -> np.ndarray:
    noise = np.random.normal(0, noise_level, x.shape)
    return np.clip(x + noise, 0.0, 1.0).astype(x.dtype)


def rotate_image(x: np.ndarray, max_angle: float = 15.0, img_shape: tuple[int, int] = (28, 28)) -> np.ndarray:
    angle = np.random.uniform(-max_angle, max_angle)
    img_2d = _to_2d(x, img_shape)
    rotated = rotate(img_2d, angle, reshape=False, mode='constant', cval=0.0)
    return _to_original_shape(np.clip(rotated, 0.0, 1.0), x.shape, x.dtype)


def shift_image(x: np.ndarray, max_shift: int = 2, img_shape: tuple[int, int] = (28, 28)) -> np.ndarray:
    dy = np.random.randint(-max_shift, max_shift + 1)
    dx = np.random.randint(-max_shift, max_shift + 1)
    img_2d = _to_2d(x, img_shape)
    shifted = shift(img_2d, [dy, dx], mode='constant', cval=0.0)
    # spline (order=3) może minimalnie wyjść poza [0,1]
    return _to_original_shape(np.clip(shifted, 0.0, 1.0), x.shape, x.dtype)


def zoom_image(x: np.ndarray, zoom_range: tuple[float, float] = (0.9, 1.1), img_shape: tuple[int, int] = (28, 28)) -> np.ndarray:
    """Przybliża/oddala obraz względem środka, zawsze zachowując rozmiar img_shape.

    Używa affine_transform, więc rozmiar wyjścia jest z definicji równy wejściu
    (wcześniejsza wersja z scipy.zoom mogła dawać niezgodne wymiary przez zaokrąglenia).
    """
    factor = np.random.uniform(*zoom_range)
    img_2d = _to_2d(x, img_shape)
    h, w = img_shape
    center = np.array([(h - 1) / 2.0, (w - 1) / 2.0])
    # mapowanie wyjście -> wejście: in = (out - center) / factor + center
    matrix = np.eye(2) / factor
    offset = center - matrix @ center
    result = affine_transform(img_2d, matrix, offset=offset, order=1, mode='constant', cval=0.0)
    return _to_original_shape(np.clip(result, 0.0, 1.0), x.shape, x.dtype)


def change_brightness(x: np.ndarray, factor_range: tuple[float, float] = (0.7, 1.3)) -> np.ndarray:
    factor = np.random.uniform(*factor_range)
    return np.clip(x * factor, 0.0, 1.0).astype(x.dtype)


def flip_horizontal(x: np.ndarray, img_shape: tuple[int, int] = (28, 28)) -> np.ndarray:
    """Odbicie lustrzane. Uwaga: dla cyfr zmienia semantykę (np. 2 -> 'odwrócone 2'),
    dlatego nie należy go używać na MNIST; ma sens np. dla Fashion-MNIST."""
    img_2d = _to_2d(x, img_shape)
    flipped = np.fliplr(img_2d)
    return _to_original_shape(np.ascontiguousarray(flipped), x.shape, x.dtype)


def flip_vertical(x: np.ndarray, img_shape: tuple[int, int] = (28, 28)) -> np.ndarray:
    img_2d = _to_2d(x, img_shape)
    return _to_original_shape(np.ascontiguousarray(np.flipud(img_2d)), x.shape, x.dtype)


def shear_image(x: np.ndarray, max_shear: float = 0.3, img_shape: tuple[int, int] = (28, 28)) -> np.ndarray:
    """Pochylenie poziome (jak pismo pochyłe) – bardzo użyteczne dla cyfr."""
    s = np.random.uniform(-max_shear, max_shear)
    img_2d = _to_2d(x, img_shape)
    h, w = img_shape
    cy = (h - 1) / 2.0
    matrix = np.array([[1.0, 0.0], [s, 1.0]])  # in_col = out_col + s * (out_row - cy)
    offset = np.array([0.0, -s * cy])
    result = affine_transform(img_2d, matrix, offset=offset, order=1, mode='constant', cval=0.0)
    return _to_original_shape(np.clip(result, 0.0, 1.0), x.shape, x.dtype)


def random_erasing(x: np.ndarray, max_size: int = 8, img_shape: tuple[int, int] = (28, 28)) -> np.ndarray:
    """Zamazuje losowy prostokąt (cutout) – odporność na braki w obrazie."""
    img_2d = _to_2d(x, img_shape).copy()
    h, w = img_shape
    eh = np.random.randint(1, max_size + 1)
    ew = np.random.randint(1, max_size + 1)
    # środek prostokąta losowany na pikselu cyfry (inaczej często zamazywałby samo tło)
    ys, xs = np.nonzero(img_2d > 0.1)
    if len(ys) > 0:
        k = np.random.randint(len(ys))
        cy, cx = ys[k], xs[k]
    else:
        cy, cx = np.random.randint(0, h), np.random.randint(0, w)
    y0 = int(np.clip(cy - eh // 2, 0, h - eh))
    x0 = int(np.clip(cx - ew // 2, 0, w - ew))
    img_2d[y0:y0 + eh, x0:x0 + ew] = 0.0
    return _to_original_shape(img_2d, x.shape, x.dtype)


def blur_image(x: np.ndarray, max_sigma: float = 1.0, img_shape: tuple[int, int] = (28, 28)) -> np.ndarray:
    sigma = np.random.uniform(0.3, max_sigma)
    img_2d = _to_2d(x, img_shape)
    blurred = gaussian_filter(img_2d, sigma=sigma)
    return _to_original_shape(np.clip(blurred, 0.0, 1.0), x.shape, x.dtype)


AUGMENTATION_METHODS = {
    "noise": add_noise,
    "rotate": rotate_image,
    "shift": shift_image,
    "zoom": zoom_image,
    "brightness": change_brightness,
    "flip": flip_horizontal,
    "flip_vertical": flip_vertical,
    "shear": shear_image,
    "erase": random_erasing,
    "blur": blur_image,
}

# metody, które potrzebują informacji o kształcie obrazu
_NEEDS_IMG_SHAPE = {"rotate", "shift", "zoom", "flip", "flip_vertical", "shear", "erase", "blur"}


def augment_dataset(
    data: list[tuple[np.ndarray, np.ndarray]],
    methods: list[str],
    copies_per_method: int = 1,
    include_original: bool = True,
    img_shape: tuple[int, int] = (28, 28),
    method_params: dict[str, dict] | None = None,
    shuffle: bool = False,
    seed: int | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Zwraca zaugmentowany zbiór danych.

    method_params: opcjonalne parametry per metoda, np. {"rotate": {"max_angle": 25}}.
    shuffle: wymieszanie wyniku (oryginały i kopie nie idą wtedy blokami).
    seed: ustawia ziarno losowości dla powtarzalności.
    """
    for method in methods:
        if method not in AUGMENTATION_METHODS:
            raise ValueError(
                f"Nieznana metoda: '{method}'. Dostępne opcje: {list(AUGMENTATION_METHODS.keys())}"
            )
    if copies_per_method < 0:
        raise ValueError("copies_per_method nie może być ujemne")

    if seed is not None:
        np.random.seed(seed)

    method_params = method_params or {}
    augmented_data = list(data) if include_original else []

    for x, y in data:
        for method_name in methods:
            func = AUGMENTATION_METHODS[method_name]
            kwargs = dict(method_params.get(method_name, {}))
            if method_name in _NEEDS_IMG_SHAPE:
                kwargs.setdefault("img_shape", img_shape)
            for _ in range(copies_per_method):
                new_x = func(x, **kwargs)
                augmented_data.append((new_x, y.copy() if hasattr(y, "copy") else y))

    if shuffle:
        np.random.shuffle(augmented_data)

    return augmented_data
