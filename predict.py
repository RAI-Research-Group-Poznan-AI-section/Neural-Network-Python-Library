import model_loader as ml

cyfra = ml.predict_image(".\\mnist_test_export\\pictures\\00000.png")
print("Przewidziana cyfra:", cyfra)