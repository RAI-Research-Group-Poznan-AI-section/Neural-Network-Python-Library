import random

import numpy as np
import data_management as dm
import os
import json
from datetime import datetime
from PIL import Image
from mathematic_functions import *

def load_data(pictures: str, labels: str) -> list[tuple[np.ndarray, int]]:
    """
    Converts pictures and labels into a format suitable for the neural network.

    Parameters:
    pictures (str): Path to the folder containing the pictures.
    labels (str): Path to the file containing the labels.

    Returns:
    list[tuple[np.ndarray, int]]: A list of tuples (x, y) where 'x' is the input vector and 'y' is the label.

    Raises:
    ValueError: If the lengths of pictures and labels do not match.
    """
    pictures = dm.pictures_load(pictures)
    labels = dm.load_labels(labels)

    if len(pictures) != len(labels):
        raise ValueError("The number of pictures must match the number of labels")

    data = []
    for x, y in zip(pictures, labels):
        vector = np.zeros((10, 1))
        vector[y] = 1.0
        data.append((x, vector))
    return data



def load_labels(labels_path: str, num_of_numbers: int = 10) -> list[int]:
    """
    Reads labels from a file, in order.

    Supported formats:
    .npy: a numpy array.
    any text file: a single column of labels, optionally preceded by a header row.

    Parameters:
    labels_path (str): The path to the labels file.
    num_of_numbers (int): The number of different labels (e.g. 10 for digits 0-9).

    Returns:
    list[int]: The labels as ints.

    Raises:
    ValueError: If a label is not a digit from 0 to num_of_numbers - 1.
    """
    if os.path.splitext(labels_path)[1].lower() == ".npy":
        raw_labels = [str(v) for v in np.load(labels_path).ravel()]
    else:
        with open(labels_path, encoding="utf-8-sig") as f:
            raw_labels = f.read().split()
        if raw_labels and raw_labels[0].isalpha():
            raw_labels = raw_labels[1:]

    valid = [str(d) for d in range(num_of_numbers)]
    labels = []
    for i, value in enumerate(raw_labels):
        if value not in valid:
            raise ValueError(f"Label {i} in '{labels_path}' must be a digit 0 to {num_of_numbers - 1}, got '{value}'")
        labels.append(int(value))
    return labels


def pictures_load(picture_path: str) -> list[np.ndarray]:
    """
    Loads every grayscale picture from a folder as a column vector, in file name order.

    Parameters:
    picture_path (str): The folder with the pictures (.png, .jpg, .jpeg, .bmp).

    Returns:
    list[np.ndarray]: The pictures as arrays of shape (width * height, 1) with values in [0, 1].

    Raises:
    ValueError: If the path is not a folder or the folder contains no pictures.
    ValueError: If a picture is not grayscale.
    """
    if not os.path.isdir(picture_path):
        raise ValueError(f"'{picture_path}' is not a folder")

    pictures = []
    for filename in sorted(os.listdir(picture_path)):
        if filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            img = Image.open(os.path.join(picture_path, filename))
            if img.mode != "L":
                raise ValueError(f"Picture '{filename}' must be grayscale, got mode '{img.mode}'")
            pictures.append(np.asarray(img, dtype=np.float64).reshape(-1, 1) / 255)

    if not pictures:
        raise ValueError(f"No pictures found in '{picture_path}'")
    return pictures


def save_training_log(epoch: int, details: str, results_dir: str = "results_of_training") -> str:
    """
    Writes one line describing an epoch of the training to log.txt. The first epoch overwrites
    the file, so it always contains only the latest training, and the next epochs are appended.

    Parameters:
    epoch (int): The number of the epoch, starting from 1.
    details (str): The description of the epoch, e.g. accuracy and learning rate.
    results_dir (str): The folder that contains log.txt. It is created if it does not exist.

    Returns:
    str: The path to the log file.
    """
    os.makedirs(results_dir, exist_ok=True)
    log_path = os.path.join(results_dir, "log.txt")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "w" if epoch == 1 else "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] epoch={epoch} | {details}\n")
    return log_path


def save_model(network, path: str = "results_of_training/model.json", accuracy: float | None = None) -> str:
    """
    Saves a network to a JSON file: its architecture, cost function, dropout setting, weights and biases.

    Parameters:
    network (polska_gurom): The network to save.
    path (str): The path of the JSON file. Missing folders are created.
    accuracy (float, optional): The validation accuracy of the network, stored as additional information.

    Returns:
    str: The path to the saved file.
    """
    cost_names = {"QuadraticCost": "quadratic", "CrossEntropyCost": "cross_entropy"}
    model = {
        "sizes": list(network.sizes),
        "cost": cost_names[network.cost.__name__],
        "dropout": bool(network.use_dropout),
        "validation_accuracy": accuracy,
        "weights": [w.tolist() for w in network.weights],
        "biases": [b.tolist() for b in network.biases],
    }
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(model, f)
    return path
