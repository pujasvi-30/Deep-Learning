import math

import numpy as np

def relu(x):
    return np.maximum(0, x)


def relu_derivative(x):
    return (x > 0).astype(float)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)

def forward_pass(x, weights, biases):

    activations = [x]
    z_values = []

    a = x

    for i in range(len(weights)):

        z = weights[i] @ a + biases[i]
        z_values.append(z)

        if i == len(weights) - 1:
            a = sigmoid(z)
        else:
            a = relu(z)

        activations.append(a)

    return activations, z_values


def backward_pass(y_true, weights, biases, activations, z_values):

    dW = []
    db = []

    # Number of layers
    L = len(weights)

    # Output activation
    y_pred = activations[-1]

    # For Mean Squared Error:
    # Loss = 1/2 * (y_pred - y_true)^2

    dz = (y_pred - y_true) * sigmoid_derivative(z_values[-1])


    for i in reversed(range(L)):

        # Gradient of weights
        dW_i = dz @ activations[i].T

        # Gradient of biases
        db_i = dz

        dW.insert(0, dW_i)
        db.insert(0, db_i)

        # Move gradient to previous layer
        if i > 0:

            da_previous = weights[i].T @ dz

            dz = da_previous * relu_derivative(z_values[i - 1])

    return dW, db


layers = [4, 8, 6, 2]

weights = []
biases = []

for i in range(len(layers) - 1):
    W = np.random.randn(layers[i + 1], layers[i]) * np.sqrt(2 / (layers[i] + layers[i + 1]))
    b = np.zeros((layers[i + 1], 1))

    weights.append(W)
    biases.append(b)



x = np.random.randn(4, 1)

# Example true output
y_true = np.array([
    [1],
    [0]
])


activations, z_values = forward_pass(
    x,
    weights,
    biases
)

y_pred = activations[-1]


dW, db = backward_pass(
    y_true,
    weights,
    biases,
    activations,
    z_values
)


print("Input:")
print(x)

print("\nTrue Output:")
print(y_true)

print("\nPredicted Output:")
print(y_pred)

print("\nOutput Shape:")
print(y_pred.shape)


print("\nGradient of Weights:")

for i in range(len(dW)):
    print(f"\nLayer {i + 1}:")
    print(dW[i])
    print("Shape:", dW[i].shape)


print("\nGradient of Biases:")

for i in range(len(db)):
    print(f"\nLayer {i + 1}:")
    print(db[i])
    print("Shape:", db[i].shape)