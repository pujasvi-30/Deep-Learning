import numpy as np
import matplotlib.pyplot as plt

# Dataset
X = np.array([
    [0, 0, 1],
    [1, 1, 1],
    [1, 0, 1],
    [0, 1, 1]
], dtype=float)

y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=float)

# Initialize weights and bias
np.random.seed(42)
W = np.random.randn(3, 1)
b = 0.0

learning_rate = 0.1
losses = []

# Sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Training
for i in range(1000):

    # Forward pass
    z = np.dot(X, W) + b
    y_pred = sigmoid(z)

    # Binary cross-entropy loss
    loss = -np.mean(y * np.log(y_pred + 1e-8) +
                    (1 - y) * np.log(1 - y_pred + 1e-8))

    # Backward pass
    dz = y_pred - y
    dW = np.dot(X.T, dz) / len(X)
    db = np.mean(dz)

    # Update weights and bias
    W -= learning_rate * dW
    b -= learning_rate * db

    losses.append(loss)

    if i % 100 == 0:
        print("Iteration:", i, "Loss:", loss)

# final predictions
print("\nFinal predictions:")
print(y_pred.round(3))

# plot training loss
plt.plot(losses)
plt.xlabel("Iterations")
plt.ylabel("Training Loss")
plt.title("Training Loss over 1000 Iterations")
plt.show()