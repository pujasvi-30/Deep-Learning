import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

# 1. Load MNIST dataset
train_data = datasets.MNIST(
    root="/home/ibab/Applications/DL/Lab8/data", train=True, download= False, transform=ToTensor()
)
test_data = datasets.MNIST(
    root="/home/ibab/Applications/DL/Lab8/data", train=False, download=False, transform=ToTensor()
)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True, num_workers=5)
test_loader = DataLoader(test_data, batch_size=64, num_workers=5)

# 2. Define the neural network
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.model(x)

model = NeuralNetwork()

# 3. Loss function and optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 4. Train the model
for epoch in range(5):
    model.train()

    for X, y in train_loader:
        prediction = model(X)
        loss = loss_fn(prediction, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print("Epoch:", epoch + 1, "Loss:", loss.item())

# 5. Test the model
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for X, y in test_loader:
        prediction = model(X)
        predicted_class = prediction.argmax(1)

        correct += (predicted_class == y).sum().item()
        total += y.size(0)

accuracy = 100 * correct / total
print("Test Accuracy:", accuracy, "%")