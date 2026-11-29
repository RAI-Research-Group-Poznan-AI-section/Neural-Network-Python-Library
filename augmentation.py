import numpy as np
from scipy.ndimage import rotate, shift, affine_transform, gaussian_filter


def _to_2d(x: np.ndarray, img_shape: tuple[int, int]) -> np.ndarray:
    """
    Reshapes a flat image vector into a 2D image.

    Parameters:
    x (np.ndarray): The flattened image, e.g. a column vector of shape (784, 1).
    img_shape (tuple[int, int]): The target (height, width) of the image.

    Returns:
    np.ndarray: The image as an array of shape img_shape.

    Raises:
    ValueError: If the number of elements in 'x' does not match img_shape.
    """
    if x.size != img_shape[0] * img_shape[1]:
        raise ValueError(
            f"Input size ({x.size}) does not match img_shape={img_shape}"
        )
    return x.reshape(img_shape)


def _to_original_shape(img_2d: np.ndarray, original_shape: tuple, dtype=None) -> np.ndarray:
    """
    Reshapes a 2D image back to the original shape of the input vector.

    Parameters:
    img_2d (np.ndarray): The 2D image.
    original_shape (tuple): The shape of the original input, e.g. (784, 1).
    dtype (optional): The dtype to cast the result to. If None, the dtype is left unchanged.

    Returns:
    np.ndarray: The image with shape original_shape.
    """
    out = img_2d.reshape(original_shape)
    return out.astype(dtype) if dtype is not None else out


def add_noise(x: np.ndarray, noise_level: float = 0.1) -> np.ndarray:
    """
    Adds Gaussian noise to an image.

    Parameters:
    x (np.ndarray): The image with values in [0, 1], in any shape.
    noise_level (float): The standard deviation of the noise.

    Returns:
    np.ndarray: The noisy image with the same shape and dtype as 'x', clipped to [0, 1].
    """
    noise = np.random.normal(0, noise_level, x.shape)
    return np.clip(x + noise, 0.0, 1.0).astype(x.dtype)


def rotate_image(x: np.ndarray, max_angle: float = 15.0, img_shape: tuple[int, int] = (28, 28)) -> np.ndarray:
    """
    Rotates an image by a random angle around its center. Empty areas are filled with 0.

    Parameters:
    x (np.ndarray): The flattened image with values in [0, 1].
    max_angle (float): The maximum rotation angle in degrees. The angle is drawn from [-max_angle, max_angle].
    img_shape (tuple[int, int]): The (height, width) of the image.

    Returns:
    np.ndarray: The rotated image with the same shape and dtype as 'x', clipped to [0, 1].

    Raises:
    ValueError: If the size of 'x' does not match img_shape.
    """
    angle = np.random.uniform(-max_angle, max_angle)
    img_2d = _to_2d(x, img_shape)
    rotated = rotate(img_2d, angle, reshape=False, mode='constant', cval=0.0)
    return _to_original_shape(np.clip(rotated, 0.0, 1.0), x.shape, x.dtype)


def shift_image(x: np.ndarray, max_shift: int = 2, img_shape: tuple[int, int] = (28, 28)) -> np.ndarray:
    """
    Shifts an image by a random number of pixels in both axes. Empty areas are filled with 0.

    Parameters:
    x (np.ndarray): The flattened image with values in [0, 1].
    max_shift (int): The maximum shift in pixels. Each axis is shifted by a value from [-max_shift, max_shift].
    img_shape (tuple[int, int]): The (height, width) of the image.

    Returns:
    np.ndarray: The shifted image with the same shape and dtype as 'x', clipped to [0, 1].

    Raises:
    ValueError: If the size of 'x' does not match img_shape.
    """
    dy = np.random.randint(-max_shift, max_shift + 1)
    dx = np.random.randint(-max_shift, max_shift + 1)
    img_2d = _to_2d(x, img_shape)
    shifted = shift(img_2d, [dy, dx], mode='constant', cval=0.0)
    return _to_original_shape(np.clip(shifted, 0.0, 1.0), x.shape, x.dtype)


def zoom_image(x: np.ndarray, zoom_range: tuple[float, float] = (0.9, 1.1), img_shape: tuple[int, int] = (28, 28)) -> np.ndarray:
    """
    Zooms an image in or out relative to its center, always keeping the original size.

    Parameters:
    x (np.ndarray): The flattened image with values in [0, 1].
    zoom_range (tuple[float, float]): The range the zoom factor is drawn from. Values above 1 zoom in, below 1 zoom out.
    img_shape (tuple[int, int]): The (height, width) of the image.

    Returns:
    np.ndarray: The zoomed image with the same shape and dtype as 'x', clipped to [0, 1].

    Raises:
    ValueError: If the size of 'x' does not match img_shape.
    """
    factor = np.random.uniform(*zoom_range)
    img_2d = _to_2d(x, img_shape)
    h, w = img_shape
    center = np.array([(h - 1) / 2.0, (w - 1) / 2.0])
    matrix = np.eye(2) / factor
    offset = center - matrix @ center
    result = affine_transform(img_2d, matrix, offset=offset, order=1, mode='constant', cval=0.0)
    return _to_original_shape(np.clip(result, 0.0, 1.0), x.shape, x.dtype)


def change_brightness(x: np.ndarray, factor_range: tuple[float, float] = (0.7, 1.3)) -> np.ndarray:
    """
    Multiplies the brightness of an image by a random factor.

    Parameters:
    x (np.ndarray): The image with values in [0, 1], in any shape.
    factor_range (tuple[float, float]): The range the brightness factor is drawn from.

    Returns:
    np.ndarray: The image with the same shape and dtype as 'x', clipped to [0, 1].
    """
    factor = np.random.uniform(*factor_range)
    return np.clip(x * factor, 0.0, 1.0).astype(x.dtype)


def flip_horizontal(x: np.ndarray, img_shape: tuple[int, int] = (28, 28)) -> np.ndarray:
    """
    Mirrors an image left to right.

    Note: for digits this changes the meaning of the image, so it should not be used for MNIST.

    Parameters:
    x (np.ndarray): The flattened image.
    img_shape (tuple[int, int]): The (height, width) of the image.

    Returns:
    np.ndarray: The flipped image with the same shape and dtype as 'x'.

    Raises:
    ValueError: If the size of 'x' does not match img_shape.
    """
    img_2d = _to_2d(x, img_shape)
    flipped = np.fliplr(img_2d)
    return _to_original_shape(np.ascontiguousarray(flipped), x.shape, x.dtype)


def flip_vertical(x: np.ndarray, img_shape: tuple[int, int] = (28, 28)) -> np.ndarray:
    """
    Mirrors an image top to bottom.

    Note: for digits this changes the meaning of the image, so it should not be used for MNIST.

    Parameters:
    x (np.ndarray): The flattened image.
    img_shape (tuple[int, int]): The (height, width) of the image.

    Returns:
    np.ndarray: The flipped image with the same shape and dtype as 'x'.

    Raises:
    ValueError: If the size of 'x' does not match img_shape.
    """
    img_2d = _to_2d(x, img_shape)
    return _to_original_shape(np.ascontiguousarray(np.flipud(img_2d)), x.shape, x.dtype)


def shear_image(x: np.ndarray, max_shear: float = 0.3, img_shape: tuple[int, int] = (28, 28)) -> np.ndarray:
    """
    Applies a random horizontal shear to an image, like slanted handwriting. Empty areas are filled with 0.

    Parameters:
    x (np.ndarray): The flattened image with values in [0, 1].
    max_shear (float): The maximum shear factor. The factor is drawn from [-max_shear, max_shear].
    img_shape (tuple[int, int]): The (height, width) of the image.

    Returns:
    np.ndarray: The sheared image with the same shape and dtype as 'x', clipped to [0, 1].

    Raises:
    ValueError: If the size of 'x' does not match img_shape.
    """
    s = np.random.uniform(-max_shear, max_shear)
    img_2d = _to_2d(x, img_shape)
    h, w = img_shape
    cy = (h - 1) / 2.0
    matrix = np.array([[1.0, 0.0], [s, 1.0]])
    offset = np.array([0.0, -s * cy])
    result = affine_transform(img_2d, matrix, offset=offset, order=1, mode='constant', cval=0.0)
    return _to_original_shape(np.clip(result, 0.0, 1.0), x.shape, x.dtype)


def random_erasing(x: np.ndarray, max_size: int = 8, img_shape: tuple[int, int] = (28, 28)) -> np.ndarray:
    """
    Erases a random rectangle of the image (cutout). The rectangle is centered on a random
    bright pixel, so that it usually covers a part of the drawn object instead of the background.

    Parameters:
    x (np.ndarray): The flattened image with values in [0, 1].
    max_size (int): The maximum height and width of the erased rectangle in pixels.
    img_shape (tuple[int, int]): The (height, width) of the image.

    Returns:
    np.ndarray: The image with the same shape and dtype as 'x', with the rectangle set to 0.

    Raises:
    ValueError: If the size of 'x' does not match img_shape.
    """
    img_2d = _to_2d(x, img_shape).copy()
    h, w = img_shape
    eh = np.random.randint(1, max_size + 1)
    ew = np.random.randint(1, max_size + 1)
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
    """
    Blurs an image with a Gaussian filter of random strength.

    Parameters:
    x (np.ndarray): The flattened image with values in [0, 1].
    max_sigma (float): The maximum standard deviation of the filter. The value is drawn from [0.3, max_sigma].
    img_shape (tuple[int, int]): The (height, width) of the image.

    Returns:
    np.ndarray: The blurred image with the same shape and dtype as 'x', clipped to [0, 1].

    Raises:
    ValueError: If the size of 'x' does not match img_shape.
    """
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
    """
    Creates an augmented dataset. Each selected method is applied separately to every original
    sample, 'copies_per_method' times, and the labels are copied unchanged.

    Parameters:
    data (list[tuple[np.ndarray, np.ndarray]]): A list of tuples (x, y), where 'x' is the flattened image and 'y' is the label vector.
    methods (list[str]): The names of the augmentation methods, keys of AUGMENTATION_METHODS.
    copies_per_method (int): The number of augmented copies created by each method for every sample.
    include_original (bool): Whether the original samples are included in the result.
    img_shape (tuple[int, int]): The (height, width) of the images.
    method_params (dict[str, dict], optional): Extra keyword arguments per method, e.g. {"rotate": {"max_angle": 25}}.
    shuffle (bool): Whether the result is shuffled, so the originals and copies are not in separate blocks.
    seed (int, optional): The seed of the random number generator, for reproducible results.

    Returns:
    list[tuple[np.ndarray, np.ndarray]]: The augmented dataset.

    Raises:
    ValueError: If a method name is unknown.
    ValueError: If 'copies_per_method' is negative.
    """
    for method in methods:
        if method not in AUGMENTATION_METHODS:
            raise ValueError(
                f"Unknown method: '{method}'. Available options: {list(AUGMENTATION_METHODS.keys())}"
            )
    if copies_per_method < 0:
        raise ValueError("copies_per_method cannot be negative")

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
