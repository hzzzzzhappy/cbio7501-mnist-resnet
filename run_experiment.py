"""Train a compact ResNet on MNIST and measure handwritten digit recognition errors."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SEED = 7501
N_DIGITS = 10


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        return torch.relu(self.main(x) + self.shortcut(x))


def build_resnet():
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        ResidualBlock(8, 8),
        ResidualBlock(8, 16, stride=2),
        ResidualBlock(16, 32, stride=2),
        nn.AdaptiveAvgPool2d((2, 2)),
        nn.Flatten(),
        nn.Linear(32 * 2 * 2, N_DIGITS),
    )


def as_dataset(images, labels):
    return TensorDataset(
        torch.from_numpy(images).unsqueeze(1),
        torch.from_numpy(labels).long(),
    )


def load_mnist(path):
    with np.load(path, allow_pickle=False) as archive:
        images, labels = archive["x_train"], archive["y_train"]
        order = np.random.default_rng(SEED).permutation(len(labels))
        train_idx, val_idx = order[5000:], order[:5000]
        return (
            as_dataset(images[train_idx], labels[train_idx]),
            as_dataset(images[val_idx], labels[val_idx]),
            as_dataset(archive["x_test"], archive["y_test"]),
        )


def smoke_splits():
    rng = np.random.default_rng(SEED)
    datasets = []
    for size in (30, 10, 10):
        images = rng.integers(0, 256, (size, 28, 28), dtype=np.uint8)
        datasets.append(as_dataset(images, np.arange(size) % N_DIGITS))
    return datasets


@torch.inference_mode()
def evaluate(model, batches):
    model.eval()
    counts = torch.zeros(N_DIGITS * N_DIGITS, dtype=torch.long)
    for images, labels in batches:
        predicted = model(images.float().div_(255)).argmax(dim=1)
        counts += torch.bincount(labels * N_DIGITS + predicted, minlength=counts.numel())
    confusion = counts.reshape(N_DIGITS, N_DIGITS)
    accuracy = confusion.diag().sum().item() / counts.sum().item()
    return accuracy, confusion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/mnist.npz"))
    parser.add_argument("--output", type=Path, default=Path("results/metrics.json"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Run one epoch on synthetic inputs without writing results.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("Epochs, batch size, and threads must be positive.")
    if not args.smoke and not args.data.is_file():
        parser.error(f"Could not find {args.data}. Run 'pixi run fetch' first.")

    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    train, valid, test = smoke_splits() if args.smoke else load_mnist(args.data)
    epochs = 1 if args.smoke else args.epochs
    generator = torch.Generator().manual_seed(SEED)
    train_batches = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator)
    valid_batches = DataLoader(valid, batch_size=args.batch_size)
    test_batches = DataLoader(test, batch_size=args.batch_size)

    model = build_resnet()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        for images, labels in train_batches:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images.float().div_(255)), labels)
            loss.backward()
            optimizer.step()
        accuracy, _ = evaluate(model, valid_batches)
        print(f"Epoch {epoch}/{epochs} | validation accuracy {accuracy:.2%}", flush=True)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test_accuracy, confusion = evaluate(model, test_batches)
    errors = [
        {"true_digit": true, "predicted_digit": predicted, "count": confusion[true, predicted].item()}
        for true in range(N_DIGITS)
        for predicted in range(N_DIGITS)
        if true != predicted and confusion[true, predicted] > 0
    ]
    errors.sort(key=lambda item: -item["count"])
    metrics = {
        "data": "synthetic smoke test" if args.smoke else "MNIST",
        "seed": SEED,
        "split_sizes": {"train": len(train), "validation": len(valid), "test": len(test)},
        "epochs": epochs,
        "selected_epoch": best_epoch,
        "validation_accuracy": best_accuracy,
        "test_accuracy": test_accuracy,
        "confusion_matrix_true_rows_predicted_columns": confusion.tolist(),
        "most_frequent_errors": errors[:5],
    }
    print(f"Test accuracy {test_accuracy:.2%}")
    if not args.smoke:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"Metrics saved to {args.output}")


if __name__ == "__main__":
    main()
