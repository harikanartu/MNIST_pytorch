import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor


# ==============================
# 1. Load MNIST
# ==============================

train_data = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor()
)

test_data = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor()
)


# ==============================
# 2. Create DataLoaders
# ==============================

train_loader = DataLoader(
    train_data,
    batch_size=64,
    shuffle=True
)

test_loader = DataLoader(
    test_data,
    batch_size=64,
    shuffle=False
)


# ==============================
# 3. Neural Network
# ==============================

class NeuralNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),

            nn.Linear(784, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.network(x)


# ==============================
# 4. Create Model
# ==============================

model = NeuralNetwork()

print(model)


# ==============================
# 5. Loss Function
# ==============================

loss_fn = nn.CrossEntropyLoss()


# ==============================
# 6. Optimizer
# ==============================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# ==============================
# 7. Training
# ==============================

epochs = 5

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for images, labels in train_loader:

        # Forward pass
        predictions = model(images)

        # Calculate loss
        loss = loss_fn(predictions, labels)

        # Clear old gradients
        optimizer.zero_grad()

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    print(
        f"Epoch {epoch + 1}/{epochs}, "
        f"Loss: {average_loss:.4f}"
    )


# ==============================
# 8. Evaluation
# ==============================

model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        predictions = model(images)

        predicted_digits = torch.argmax(
            predictions,
            dim=1
        )

        total += labels.size(0)

        correct += (
            predicted_digits == labels
        ).sum().item()


accuracy = 100 * correct / total

print(f"\nTest Accuracy: {accuracy:.2f}%")
import matplotlib.pyplot as plt

# Take an image from MNIST test data
image, label = test_data[0]

model.eval()

with torch.no_grad():
    output = model(image.unsqueeze(0))
    prediction = torch.argmax(output, dim=1).item()

print("Actual digit:", label)
print("Predicted digit:", prediction)

plt.imshow(image.squeeze(), cmap="gray")
plt.title(f"Actual: {label} | Predicted: {prediction}")
plt.show()