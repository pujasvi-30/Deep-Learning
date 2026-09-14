import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import Callback
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras import Sequential
from tensorflow.keras.initializers import RandomNormal
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.metrics import accuracy_score

# Set random seeds
tf.random.set_seed(42)
np.random.seed(42)


# Create dataset


X, y = make_circles(
    n_samples=1000,
    factor=0.5,
    noise=0.1
)

plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], c=y)
plt.title("Two Circles Dataset")
plt.xlabel("X1")
plt.ylabel("X2")
plt.show()



# Simple 3-layer network with ReLU


model = Sequential([
    Input(shape=(2,)),
    Dense(5, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    X, y,
    batch_size=32,
    epochs=100,
    verbose=0
)

print("\n3-layer network with ReLU:")
print(model.evaluate(X, y))


# 3-layer network with Sigmoid


model = Sequential([
    Input(shape=(2,)),
    Dense(5, activation="sigmoid"),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    X, y,
    batch_size=32,
    epochs=100,
    verbose=0
)

print("\n3-layer network with Sigmoid:")
print(model.evaluate(X, y))



# Deep network with Sigmoid


model = Sequential([
    Input(shape=(2,)),
    Dense(5, activation="sigmoid"),
    Dense(5, activation="sigmoid"),
    Dense(5, activation="sigmoid"),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    X, y,
    batch_size=32,
    epochs=100,
    verbose=0
)

print("\nDeep network with Sigmoid:")
print(model.evaluate(X, y))



# Callback to capture weights


class WeightCapture(Callback):

    def __init__(self):
        super().__init__()
        self.weights_history = []
        self.epochs = []

    def on_epoch_end(self, epoch, logs=None):

        self.epochs.append(epoch)

        weight = {}

        for layer in self.model.layers:

            if not layer.weights:
                continue

            name = layer.weights[0].name.split("/")[0]

            weight[name] = layer.weights[0].numpy()

        self.weights_history.append(weight)



# Create deep MLP


def make_mlp(activation, initializer, name):

    model = Sequential([
        Input(shape=(2,), name=name + "0"),

        Dense(
            5,
            activation=activation,
            kernel_initializer=initializer,
            name=name + "1"
        ),

        Dense(
            5,
            activation=activation,
            kernel_initializer=initializer,
            name=name + "2"
        ),

        Dense(
            5,
            activation=activation,
            kernel_initializer=initializer,
            name=name + "3"
        ),

        Dense(
            5,
            activation=activation,
            kernel_initializer=initializer,
            name=name + "4"
        ),

        Dense(
            1,
            activation="sigmoid",
            kernel_initializer=initializer,
            name=name + "5"
        )
    ])

    return model



# Plot weights


def plotweight(capture_cb):

    fig, ax = plt.subplots(
        2, 1,
        sharex=True,
        constrained_layout=True,
        figsize=(8, 10)
    )

    ax[0].set_title("Mean Weight")

    for key in capture_cb.weights_history[0]:

        ax[0].plot(
            capture_cb.epochs,
            [
                w[key].mean()
                for w in capture_cb.weights_history
            ],
            label=key
        )

    ax[0].legend()

    ax[1].set_title("Standard Deviation of Weights")

    for key in capture_cb.weights_history[0]:

        ax[1].plot(
            capture_cb.epochs,
            [
                w[key].std()
                for w in capture_cb.weights_history
            ],
            label=key
        )

    ax[1].legend()

    plt.show()



# Initialize parameters


initializer = RandomNormal(
    mean=0,
    stddev=1
)

batch_size = 32
n_epochs = 100



#  Sigmoid model


model = make_mlp(
    "sigmoid",
    initializer,
    "sigmoid"
)

capture_cb = WeightCapture()

model.compile(
    optimizer="rmsprop",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nSigmoid model")
print(
    "Before training: Accuracy",
    accuracy_score(
        y,
        (model(X).numpy() > 0.5).astype(int).flatten()
    )
)

model.fit(
    X,
    y,
    batch_size=batch_size,
    epochs=n_epochs,
    callbacks=[capture_cb],
    verbose=0
)

print(
    "After training: Accuracy",
    accuracy_score(
        y,
        (model(X).numpy() > 0.5).astype(int).flatten()
    )
)

print(model.evaluate(X, y))

plotweight(capture_cb)



#  Tanh model


model = make_mlp(
    "tanh",
    initializer,
    "tanh"
)

capture_cb = WeightCapture()

model.compile(
    optimizer="rmsprop",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nTanh model")

print(
    "Before training: Accuracy",
    accuracy_score(
        y,
        (model(X).numpy() > 0.5).astype(int).flatten()
    )
)

model.fit(
    X,
    y,
    batch_size=batch_size,
    epochs=n_epochs,
    callbacks=[capture_cb],
    verbose=0
)

print(
    "After training: Accuracy",
    accuracy_score(
        y,
        (model(X).numpy() > 0.5).astype(int).flatten()
    )
)

print(model.evaluate(X, y))

plotweight(capture_cb)



#  ReLU model


model = make_mlp(
    "relu",
    initializer,
    "relu"
)

capture_cb = WeightCapture()

model.compile(
    optimizer="rmsprop",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nReLU model")

print(
    "Before training: Accuracy",
    accuracy_score(
        y,
        (model(X).numpy() > 0.5).astype(int).flatten()
    )
)

model.fit(
    X,
    y,
    batch_size=batch_size,
    epochs=n_epochs,
    callbacks=[capture_cb],
    verbose=0
)

print(
    "After training: Accuracy",
    accuracy_score(
        y,
        (model(X).numpy() > 0.5).astype(int).flatten()
    )
)

print(model.evaluate(X, y))

plotweight(capture_cb)



#  Gradient calculation



loss_fn = tf.keras.losses.BinaryCrossentropy()


def train_model(
    X,
    y,
    model,
    n_epochs=n_epochs,
    batch_size=batch_size
):
    optimizer = tf.keras.optimizers.RMSprop()

    train_dataset = tf.data.Dataset.from_tensor_slices(
        (X, y)
    )

    train_dataset = train_dataset.shuffle(
        buffer_size=1024
    ).batch(batch_size)

    gradhistory = []
    losshistory = []

    for epoch in range(n_epochs):

        for step, (x_batch_train, y_batch_train) in enumerate(
            train_dataset
        ):

            with tf.GradientTape() as tape:

                y_pred = model(
                    x_batch_train,
                    training=True
                )

                loss_value = loss_fn(
                    y_batch_train,
                    y_pred
                )

            grads = tape.gradient(
                loss_value,
                model.trainable_weights
            )

            optimizer.apply_gradients(
                zip(grads, model.trainable_weights)
            )

            # Record gradient after first batch
            if step == 0:

                data = {}

                for g, w in zip(
                    grads,
                    model.trainable_weights
                ):

                    if "kernel" not in w.name:
                        continue

                    name = w.name.split("/")[0]

                    data[name] = g.numpy()

                gradhistory.append(data)
                losshistory.append(
                    loss_value.numpy()
                )

    return gradhistory, losshistory



# Plot gradients


def plot_gradient(
    gradhistory,
    losshistory
):

    fig, ax = plt.subplots(
        3,
        1,
        sharex=True,
        constrained_layout=True,
        figsize=(8, 12)
    )

    # Mean gradient
    ax[0].set_title("Mean Gradient")

    for key in gradhistory[0]:

        ax[0].plot(
            range(len(gradhistory)),
            [
                w[key].mean()
                for w in gradhistory
            ],
            label=key
        )

    ax[0].legend()

    # Standard deviation
    ax[1].set_title(
        "Standard Deviation of Gradient"
    )

    for key in gradhistory[0]:

        ax[1].semilogy(
            range(len(gradhistory)),
            [
                w[key].std()
                for w in gradhistory
            ],
            label=key
        )

    ax[1].legend()

    # Loss
    ax[2].set_title("Loss")

    ax[2].plot(
        range(len(losshistory)),
        losshistory
    )

    ax[2].set_xlabel("Epoch")

    plt.show()



# Gradient for Sigmoid


model = make_mlp(
    "sigmoid",
    initializer,
    "sigmoid"
)

print("\nGradient analysis - Sigmoid")

print(
    "Before training: Accuracy",
    accuracy_score(
        y,
        (model(X).numpy() > 0.5).astype(int).flatten()
    )
)

gradhistory, losshistory = train_model(
    X,
    y,
    model
)

print(
    "After training: Accuracy",
    accuracy_score(
        y,
        (model(X).numpy() > 0.5).astype(int).flatten()
    )
)

plot_gradient(
    gradhistory,
    losshistory
)



# Gradient for Tanh


model = make_mlp(
    "tanh",
    initializer,
    "tanh"
)

print("\nGradient analysis - Tanh")

print(
    "Before training: Accuracy",
    accuracy_score(
        y,
        (model(X).numpy() > 0.5).astype(int).flatten()
    )
)

gradhistory, losshistory = train_model(
    X,
    y,
    model
)

print(
    "After training: Accuracy",
    accuracy_score(
        y,
        (model(X).numpy() > 0.5).astype(int).flatten()
    )
)

plot_gradient(
    gradhistory,
    losshistory
)


#  Gradient for ReLU

model = make_mlp(
    "relu",
    initializer,
    "relu"
)

print("\nGradient analysis - ReLU")

print(
    "Before training: Accuracy",
    accuracy_score(
        y,
        (model(X).numpy() > 0.5).astype(int).flatten()
    )
)

gradhistory, losshistory = train_model(
    X,
    y,
    model
)

print(
    "After training: Accuracy",
    accuracy_score(
        y,
        (model(X).numpy() > 0.5).astype(int).flatten()
    )
)

plot_gradient(
    gradhistory,
    losshistory
)