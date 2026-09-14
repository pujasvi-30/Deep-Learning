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

    # Final prediction
    y_pred = activations[-1]

    # Output layer error
    dz = (y_pred - y_true) * sigmoid_derivative(z_values[-1])

    # Move backwards through the network
    for i in reversed(range(L)):

        # Gradient of weights
        dW_i = dz @ activations[i].T

        # Gradient of biases
        db_i = dz

        # Store gradients
        dW.insert(0, dW_i)
        db.insert(0, db_i)

        # Calculate gradient for previous layer
        if i > 0:

            da_previous = weights[i].T @ dz

            dz = da_previous * relu_derivative(z_values[i - 1])

    return dW, db




# Layer sizes
layers = [1]


x = np.array([
    [0,0,1],
    [1,1,1],
    [1,0,1],
    [0,1,1]
], dtype=float)


y_true = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=float)


weights = []
biases = []

for i in range(len(layers) - 1):

    W = np.random.randn(
        layers[i + 1],
        layers[i]
    ) * np.sqrt(2 / layers[i])

    b = np.zeros(
        (layers[i + 1], 1)
    )

    weights.append(W)
    biases.append(b)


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

print("\nActivation shapes:")

for i, a in enumerate(activations):
    print(f"a{i}: {a.shape}")

print("\nWeight gradient shapes:")

for i, dw in enumerate(dW):
    print(f"dW{i+1}: {dw.shape}")

print("\nBias gradient shapes:")

for i, db_i in enumerate(db):
    print(f"db{i+1}: {db_i.shape}")