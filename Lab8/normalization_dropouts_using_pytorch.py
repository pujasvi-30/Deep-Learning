import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

# FNN MODEL

class NeuralNetwork(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_sizes,
        output_size,
        normalization=None,
        dropout=0.0
    ):

        super().__init__()

        layers = []
        in_features = input_size

        # Create hidden layers
        for hidden_size in hidden_sizes:

            # Linear layer
            layers.append(
                nn.Linear(in_features, hidden_size)
            )

            # Normalization
            if normalization == "batch":
                layers.append(
                    nn.BatchNorm1d(hidden_size)
                )

            elif normalization == "layer":
                layers.append(
                    nn.LayerNorm(hidden_size)
                )

            # Activation
            layers.append(nn.ReLU())

            # Dropout
            if dropout > 0:
                layers.append(
                    nn.Dropout(dropout)
                )

            in_features = hidden_size

        # Output layer
        layers.append(
            nn.Linear(in_features, output_size)
        )

        self.network = nn.Sequential(*layers)


    def forward(self, x):

        x = torch.flatten(x, start_dim=1)

        return self.network(x)



# LOAD DATA


def load_data():

    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True)
    ])

    train_data = datasets.FashionMNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    test_data = datasets.FashionMNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    return train_data, test_data



# TRAIN


def train(model, dataloader, loss_fn, optimizer, device, epochs):

    for epoch in range(epochs):

        model.train()

        total_loss = 0

        for X, y in dataloader:

            X = X.to(device)
            y = y.to(device)

            # Forward pass
            prediction = model(X)

            # Loss
            loss = loss_fn(prediction, y)

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(dataloader)

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"- Loss: {average_loss:.4f}"
        )



# TEST


def test(model, dataloader, device):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for X, y in dataloader:

            X = X.to(device)
            y = y.to(device)

            prediction = model(X)

            correct += (
                prediction.argmax(1) == y
            ).sum().item()

            total += y.size(0)

    accuracy = 100 * correct / total

    print(f"Test Accuracy: {accuracy:.2f}%")

    return accuracy


# OPTIMIZER


def get_optimizer(name, model, lr=0.01):

    if name == "SGD":

        return torch.optim.SGD(
            model.parameters(),
            lr=lr
        )

    elif name == "Momentum":

        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=0.9
        )

    elif name == "AdaGrad":

        return torch.optim.Adagrad(
            model.parameters(),
            lr=lr
        )

    elif name == "Adam":

        return torch.optim.Adam(
            model.parameters(),
            lr=lr
        )

    else:

        raise ValueError(
            "Unknown optimizer"
        )



# EXPERIMENT


def run_experiment(
    name,
    normalization=None,
    dropout=0.0,
    optimizer_name="SGD",
    lr=0.01
):

    print("\n==============================")
    print(name)
    print("==============================")

    model = NeuralNetwork(
        input_size=28 * 28,
        hidden_sizes=[512, 512],
        output_size=10,
        normalization=normalization,
        dropout=dropout
    ).to(device)

    loss_fn = nn.CrossEntropyLoss()

    optimizer = get_optimizer(
        optimizer_name,
        model,
        lr
    )

    train(
        model,
        train_dataloader,
        loss_fn,
        optimizer,
        device,
        epochs=5
    )

    return test(
        model,
        test_dataloader,
        device
    )



# MAIN


if __name__ == "__main__":

    # Data
    train_data, test_data = load_data()

    train_dataloader = DataLoader(
        train_data,
        batch_size=64,
        shuffle=True
    )

    test_dataloader = DataLoader(
        test_data,
        batch_size=64,
        shuffle=False
    )

    # Device
    device = (
        torch.accelerator.current_accelerator().type
        if torch.accelerator.is_available()
        else "cpu"
    )

    print("Using:", device)


    #  BATCH NORMALIZATION


    run_experiment(
        "Batch Normalization",
        normalization="batch"
    )



    # LAYER NORMALIZATION


    run_experiment(
        "Layer Normalization",
        normalization="layer"
    )



    # DROPOUT


    run_experiment(
        "Dropout",
        dropout=0.5
    )



    #SGD


    run_experiment(
        "SGD",
        optimizer_name="SGD",
        lr=0.01
    )



    #  MOMENTUM


    run_experiment(
        "Momentum",
        optimizer_name="Momentum",
        lr=0.01
    )



    #  ADAGRAD


    run_experiment(
        "AdaGrad",
        optimizer_name="AdaGrad",
        lr=0.01
    )



    # ADAM


    run_experiment(
        "Adam",
        optimizer_name="Adam",
        lr=0.001
    )