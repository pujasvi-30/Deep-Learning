import numpy as np

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def forward_pass(x, weights, biases, activation=relu, output_activation=sigmoid):

    a = x

    for i in range(len(weights)):
        z = weights[i] @ a + biases[i]

        if i == len(weights) - 1:
            a = output_activation(z)
        else:
            a = activation(z)

    return a

# Input features
x = np.random.randn(4, 1)

weights = [
    np.random.randn(6, 4),   # Input → H1
    np.random.randn(5, 6),   # H1 → H2
    np.random.randn(2, 5)    # H2 → Output
]

biases = [
    np.random.randn(6, 1),
    np.random.randn(5, 1),
    np.random.randn(2, 1)
]

output = forward_pass(x, weights, biases)

print(output)

layers = [4, 8, 6, 2]

weights = []
biases = []

for i in range(len(layers) - 1):
    W = np.random.randn(layers[i + 1], layers[i]) * 0.01
    b = np.zeros((layers[i + 1], 1))

    weights.append(W)
    biases.append(b)