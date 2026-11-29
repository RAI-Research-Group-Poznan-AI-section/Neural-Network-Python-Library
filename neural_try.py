import augmentation as aug
import main_class as nn
from example_of_usage import export_mnist_test

export_mnist_test(n=10000)

all_data = nn.load_data(".\\mnist_test_export\\pictures", ".\\mnist_test_export\\labels.csv")
train_data  = all_data[:7000]
val_data    = all_data[7000:8000]
unseen_data = all_data[8000:]

augmented_train = aug.augment_dataset(
    train_data,
    methods=["shift", "rotate", "zoom", "shear", "noise"],
    copies_per_method=1,
    shuffle=True,
    seed=42,
)

neural_network = nn.polska_gurom([784, 64, 10], cost="cross_entropy", dropout=True)

neural_network.train(augmented_train, epochs=30, batch_size=10, learning_rate=0.5, test_data=val_data)


correct = neural_network.result_test_data(unseen_data)
accuracy = correct / len(unseen_data)
print(f"\nPoprawnie odgadnięte na niewidzianym zbiorze: {correct}/{len(unseen_data)} ({accuracy:.2%})")