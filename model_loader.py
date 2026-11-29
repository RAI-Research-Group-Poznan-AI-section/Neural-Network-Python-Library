import json
import os

import numpy as np
from PIL import Image

import main_class as nn

DEFAULT_MODEL_PATH = os.path.join("results_of_training", "model.json")


def load_model(path: str = DEFAULT_MODEL_PATH) -> nn.polska_gurom:
    """
    Rebuilds a trained network from a JSON file created by save_model.

    Parameters:
    path (str): The path to the JSON file.

    Returns:
    polska_gurom: The network with the saved architecture, cost function, weights and biases.

    Raises:
    FileNotFoundError: If the model file does not exist.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model file '{path}' does not exist. Train a network first.")
    with open(path, encoding="utf-8") as f:
        model = json.load(f)

    network = nn.polska_gurom(model["sizes"], cost=model["cost"], dropout=model["dropout"])
    network.weights = [np.array(w, dtype=np.float64) for w in model["weights"]]
    network.biases = [np.array(b, dtype=np.float64) for b in model["biases"]]
    return network


def check_model(data: list, path: str = DEFAULT_MODEL_PATH) -> float:
    """
    Loads a saved model and evaluates it on a dataset. Prints the number of correct predictions.

    Parameters:
    data (list): A list of tuples (x, y), where 'x' is the input column vector and 'y' is the label vector.
    path (str): The path to the JSON file with the model.

    Returns:
    float: The accuracy, a value between 0 and 1.

    Raises:
    FileNotFoundError: If the model file does not exist.
    ValueError: If the dataset is empty.
    """
    network = load_model(path)
    correct = network.result_test_data(data)
    accuracy = correct / len(data)
    print(f"Model '{path}': {correct}/{len(data)} correct ({accuracy:.2%})")
    return accuracy


def predict(x: np.ndarray, path: str = DEFAULT_MODEL_PATH) -> int:
    """
    Loads a saved model and predicts the class of a single input.

    Parameters:
    x (np.ndarray): The input column vector of shape (sizes[0], 1).
    path (str): The path to the JSON file with the model.

    Returns:
    int: The index of the predicted class.

    Raises:
    FileNotFoundError: If the model file does not exist.
    ValueError: If 'x' does not match the input layer of the network.
    """
    network = load_model(path)
    return int(np.argmax(network.feedforward(x)))


def predict_image(
    image_path: str,
    model_path: str = DEFAULT_MODEL_PATH,
    img_shape: tuple[int, int] = (28, 28),
) -> int:
    """
    Loads a single image file from disk, converts it to grayscale of size img_shape,
    and predicts its class using a saved model.

    Parameters:
    image_path (str): The path to the image file (.png, .jpg, .jpeg, .bmp).
    model_path (str): The path to the JSON file with the model.
    img_shape (tuple[int, int]): Target (height, width) expected by the network.

    Returns:
    int: The index of the predicted class.

    Raises:
    FileNotFoundError: If the image file or the model file does not exist.
    ValueError: If the resized image does not match the input layer of the network.
    """
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image file '{image_path}' does not exist.")
    img = Image.open(image_path).convert("L")
    if img.size != (img_shape[1], img_shape[0]):
        img = img.resize((img_shape[1], img_shape[0]))
    x = np.asarray(img, dtype=np.float64).reshape(-1, 1) / 255.0
    return predict(x, path=model_path)


if __name__ == "__main__":
    test_data = nn.load_data(
        os.path.join("mnist_test_export", "pictures"),
        os.path.join("mnist_test_export", "labels.csv"),
    )
    check_model(test_data[8000:])
