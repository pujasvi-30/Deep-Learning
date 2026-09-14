import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2



# 1. BATCH NORMALIZATION FROM SCRATCH

class MyBatchNorm(nn.Module):

    def __init__(self, features):
        super().__init__()

        self.gamma = nn.Parameter(torch.ones(features))
        self.beta = nn.Parameter(torch.zeros(features))

    def forward(self, x):

        mean = x.mean(dim=0)
        var = x.var(dim=0, unbiased=False)

        x = (x - mean) / torch.sqrt(var + 1e-5)

        return self.gamma * x + self.beta



# 2. LAYER NORMALIZATION FROM SCRATCH


class MyLayerNorm(nn.Module):

    def __init__(self, features):
        super().__init__()

        self.gamma = nn.Parameter(torch.ones(features))
        self.beta = nn.Parameter(torch.zeros(features))

    def forward(self, x):

        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)

        x = (x - mean) / torch.sqrt(var + 1e-5)

        return self.gamma * x + self.beta



# 3. DROPOUT FROM SCRATCH


class MyDropout(nn.Module):

    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):

        if not self.training:
            return x

        mask = (torch.rand_like(x) > self.p).float()

        return x * mask / (1 - self.p)



# 4. NEURAL NETWORK


class NeuralNetwork(nn.Module):

    def __init__(self, normalization=None, dropout=False):

        super().__init__()

        self.flatten = nn.Flatten()

        self.linear1 = nn.Linear(28 * 28, 512)

        # Normalization
        if normalization == "batch":
            self.norm = MyBatchNorm(512)

        elif normalization == "layer":
            self.norm = MyLayerNorm(512)

        else:
            self.norm = nn.Identity()

        self.relu1 = nn.ReLU()

        # Dropout
        if dropout:
            self.dropout = MyDropout(0.5)
        else:
            self.dropout = nn.Identity()

        self.linear2 = nn.Linear(512, 512)
        self.relu2 = nn.ReLU()

        self.linear3 = nn.Linear(512, 10)

    def forward(self, x):

        x = self.flatten(x)

        x = self.linear1(x)
        x = self.norm(x)
        x = self.relu1(x)
        x = self.dropout(x)

        x = self.linear2(x)
        x = self.relu2(x)

        x = self.linear3(x)

        return x



# 5. LOAD DATA


def load_data():

    training_data = datasets.FashionMNIST(
        root="./data",
        train=True,
        download=True,
        transform=v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True)
        ])
    )

    test_data = datasets.FashionMNIST(
        root="./data",
        train=False,
        download=True,
        transform=v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True)
        ])
    )

    return training_data, test_data



# 6. TRAIN


def train(dataloader, model, loss_fn, optimizer, device, epochs):

    for epoch in range(epochs):

        model.train()

        for X, y in dataloader:

            X = X.to(device)
            y = y.to(device)

            # Prediction
            pred = model(X)

            # Calculate loss
            loss = loss_fn(pred, y)

            # Backpropagation
            loss.backward()

            # Update weights
            optimizer.step()

            # Clear gradients
            optimizer.zero_grad()

        print(
            f"Epoch {epoch + 1}/{epochs}, "
            f"Loss: {loss.item():.4f}"
        )



# 7. TEST


def test(dataloader, model, loss_fn, device):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for X, y in dataloader:

            X = X.to(device)
            y = y.to(device)

            pred = model(X)

            correct += (pred.argmax(1) == y).sum().item()
            total += y.size(0)

    accuracy = 100 * correct / total

    print(f"Test Accuracy: {accuracy:.2f}%")

    return accuracy



# 8. RUN EXPERIMENT


def run_experiment(name, normalization=None, dropout=False,
                   optimizer_name="SGD"):

    print("\n====================================")
    print(name)
    print("====================================")

    # Create model
    model = NeuralNetwork(
        normalization=normalization,
        dropout=dropout
    ).to(device)

    # Loss
    loss_fn = nn.CrossEntropyLoss()

    # Choose optimizer
    if optimizer_name == "SGD":

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.01
        )

    elif optimizer_name == "Momentum":

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.01,
            momentum=0.9
        )

    elif optimizer_name == "AdaGrad":

        optimizer = torch.optim.Adagrad(
            model.parameters(),
            lr=0.01
        )

    elif optimizer_name == "Adam":

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=0.001
        )

    # Train
    train(
        train_dataloader,
        model,
        loss_fn,
        optimizer,
        device,
        epochs=5
    )

    # Test
    accuracy = test(
        test_dataloader,
        model,
        loss_fn,
        device
    )

    return accuracy



# 9. MAIN


if __name__ == "__main__":

    # Load data
    training_data, test_data = load_data()

    train_dataloader = DataLoader(
        training_data,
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




    # Batch Normalization


    run_experiment(
        "Batch Normalization",
        normalization="batch"
    )



    # Layer Normalization


    run_experiment(
        "Layer Normalization",
        normalization="layer"
    )



    # Dropout


    run_experiment(
        "Dropout",
        dropout=True
    )



    # Optimizers

    run_experiment(
        "SGD",
        optimizer_name="SGD"
    )

    run_experiment(
        "SGD with Momentum",
        optimizer_name="Momentum"
    )

    run_experiment(
        "AdaGrad",
        optimizer_name="AdaGrad"
    )

    run_experiment(
        "Adam",
        optimizer_name="Adam"
    )