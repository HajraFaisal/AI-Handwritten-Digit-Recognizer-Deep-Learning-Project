"""
Train a CNN on the MNIST handwritten digit dataset using PyTorch.

Usage:
    python train.py --epochs 10 --batch-size 64 --lr 1e-3

Outputs:
    digit_cnn.pth        - trained model weights
    training_curve.png   - loss/accuracy plot over training
"""

import argparse
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import DigitCNN


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Apple Silicon
        return torch.device("mps")
    return torch.device("cpu")


def get_dataloaders(batch_size: int, data_dir: str = "./data"):
    # Standard MNIST normalization constants (mean/std of the training set)
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    train_ds = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(data_dir, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=1000, shuffle=False, num_workers=2)

    return train_loader, test_loader


def train_one_epoch(model, device, loader, optimizer, criterion, epoch, log_interval=200):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(loader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * data.size(0)
        pred = output.argmax(dim=1)
        correct += (pred == target).sum().item()
        total += target.size(0)

        if batch_idx % log_interval == 0:
            print(
                f"Epoch {epoch} [{batch_idx * len(data)}/{len(loader.dataset)}] "
                f"Loss: {loss.item():.4f}"
            )

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, device, loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for data, target in loader:
        data, target = data.to(device), target.to(device)
        output = model(data)
        loss = criterion(output, target)

        total_loss += loss.item() * data.size(0)
        pred = output.argmax(dim=1)
        correct += (pred == target).sum().item()
        total += target.size(0)

    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser(description="Train an MNIST digit classifier")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--out", type=str, default="digit_cnn.pth")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    train_loader, test_loader = get_dataloaders(args.batch_size, args.data_dir)

    model = DigitCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.85)

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    best_acc = 0.0
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, device, train_loader, optimizer, criterion, epoch
        )
        test_loss, test_acc = evaluate(model, device, test_loader, criterion)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"test_loss={test_loss:.4f} test_acc={test_acc:.4f}"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), args.out)
            print(f"  -> New best model saved to {args.out} (acc={best_acc:.4f})")

    elapsed = time.time() - start
    print(f"\nTraining complete in {elapsed:.1f}s. Best test accuracy: {best_acc:.4f}")

    # Plot and save training curves
    try:
        import matplotlib.pyplot as plt

        epochs_range = range(1, args.epochs + 1)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))

        axes[0].plot(epochs_range, history["train_loss"], label="Train Loss")
        axes[0].plot(epochs_range, history["test_loss"], label="Test Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Loss over Training")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(epochs_range, history["train_acc"], label="Train Acc")
        axes[1].plot(epochs_range, history["test_acc"], label="Test Acc")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].set_title("Accuracy over Training")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig("training_curve.png", dpi=150)
        print("Saved training_curve.png")
    except ImportError:
        print("matplotlib not installed; skipping plot generation.")


if __name__ == "__main__":
    main()
