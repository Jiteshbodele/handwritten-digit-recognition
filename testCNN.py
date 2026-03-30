import torch
from trainCNN import CNNNetwork, download_mnist

# class mapping
classMapping = [str(i) for i in range(10)]

def predict(model, input, target, classMapping):
    model.eval()
    with torch.no_grad():
        predictions = model(input)
        predictIndex = predictions[0].argmax(0)
        predicted = classMapping[predictIndex]
        expected = classMapping[target]
        return predicted, expected, predictIndex, target

if __name__ == "__main__":
    # load back model
    CNN = CNNNetwork()
    stateDict = torch.load("CNN.pth", map_location="cpu")
    CNN.load_state_dict(stateDict)

    # load mnist test dataset
    _, validationData = download_mnist()

    correct = 0
    total = 0

    # iterate over dataset once
    for input, target in validationData:
        # flatten input if needed (CNNNetwork usually expects [batch, 784])
        input = input.unsqueeze(0)   # adds batch dimension, shape [1, 1, 28, 28]


        predicted, expected, predIndex, targetIndex = predict(CNN, input, target, classMapping)

        if predIndex == targetIndex:
            correct += 1
        total += 1

    accuracy = correct / total * 100
    print(f"Accuracy over validation dataset: {accuracy:.2f}%")
