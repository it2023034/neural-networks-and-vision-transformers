import numpy as np
import time
from sklearn import datasets
from sklearn import model_selection
from sklearn import preprocessing
from sklearn import metrics

import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader

class BreastCancerDataset(Dataset):
    def __init__(self, X, y):
        # Convert arrays into PyTorch tensors
        self.X = X.to(torch.float32)
        self.y = y.to(torch.float32).unsqueeze(1)

    def __len__(self):
        return self.y.shape[0]

    # Return a single sample
    def __getitem__(self, idx):
        return self.X[idx, :], self.y[idx]

class BreastCancerNN(nn.Module):
    def __init__(self, input_size, hidden_size = 10):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size) # Hidden layer
        self.fc2 = nn.Linear(hidden_size, 1) # Output layer

    def forward(self, x):
        # Apply Sigmoid activation to the hidden and output layer
        x = torch.sigmoid(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        return x

def train_one_epoch(model, dataloader, loss_fn, optimizer, device):
    model.train() # Set to training mode
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        pred = model(X) # Forward Pass
        loss = loss_fn(pred, y) # Loss calculation

        loss.backward() # Backpropagation
        optimizer.step() # Update weight
        optimizer.zero_grad() # Clear gradients


def test(model, dataloader, loss_fn, device):
    num_batches = len(dataloader)
    size = len(dataloader.dataset)
    model.eval() # Set to evaluation mode
    loss, correct = 0, 0

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X) # Model predictions
            loss += loss_fn(pred, y).item()
            yhat = (pred >= 0.5).type(torch.float32) # Convert to binary predictions (0.5 threshold)
            correct += (yhat == y).type(torch.float32).sum().item() # Calculation of correct predictions

    # Calculate average loss and total accuracy for the dataset
    loss /= num_batches
    acc = correct / size

    return loss, acc


def experiment3():
    # CPU only
    device = torch.device("cpu")
    print("Device:", device)

    # Load Dataset for breast_cancer
    d = datasets.load_breast_cancer()
    X = d.data
    y = d.target

    start_time = time.time() # Start the timer

    accuracies = np.array([])
    for i in range(20):
        # Split the dataset, training(70%)-testing(30%)
        X_train, X_test, y_train, y_test = model_selection.train_test_split(
            X, y, train_size=0.7, random_state=i)

        scaler = preprocessing.MinMaxScaler()  # Compress data into [0,1]
        X_train_s = scaler.fit_transform(X_train)  # Min/Max and scale
        X_test_s = scaler.transform(X_test)  # Scale only to avoid data leakage

        # Convert arrays into PyTorch tensors
        xtr = torch.from_numpy(X_train_s)
        ytr = torch.from_numpy(y_train)
        xte = torch.from_numpy(X_test_s)
        yte = torch.from_numpy(y_test)

        # Create Dataset objects
        train_ds = BreastCancerDataset(xtr, ytr)
        test_ds = BreastCancerDataset(xte, yte)

        # Create Dataloaders
        batch_size = 64
        train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        test_dl = DataLoader(test_ds, batch_size=batch_size)


        model = BreastCancerNN(input_size=xtr.shape[1]).to(device) # Initialize the nn with the parameters
        optimizer = optim.SGD(model.parameters(), lr=0.01) # Initialize optimizer
        loss_fn = nn.BCELoss() # Initialize loss function BCE

        epochs = 1000
        for epoch in range(epochs):
            train_one_epoch(model, train_dl, loss_fn, optimizer, device)

        # Evaluation of model after training
        test_loss, test_acc = test(model, test_dl, loss_fn, device)
        accuracies = np.append(accuracies, test_acc)
        print(f"Iteration {i + 1}/20 || Loss: {test_loss:.4f} | Accuracy: {test_acc:.4f}")

    end_time = time.time()  # Stop the timer
    total_time = end_time - start_time  # Calculate total time

    # Compute and print final metrics
    print(f"\nMean Accuracy: {np.mean(accuracies):.4f}")
    print(f"Standard Deviation: {np.std(accuracies):.4f}")
    print(f"Total Time: {total_time:.2f} seconds")

if __name__ == "__main__":
    experiment3()