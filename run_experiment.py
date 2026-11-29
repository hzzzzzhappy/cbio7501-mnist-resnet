"""Compare matched residual and plain CNNs on the official PathMNIST splits."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


N_CLASSES = 9
SAMPLE_SEED = 7501
WIDTH = 16


class Block(nn.Module):
    def __init__(self, residual):
        super().__init__()
        self.residual = residual
        self.layers = nn.Sequential(
            nn.Conv2d(WIDTH, WIDTH, 3, padding=1, bias=False),
            nn.BatchNorm2d(WIDTH),
            nn.ReLU(),
            nn.Conv2d(WIDTH, WIDTH, 3, padding=1, bias=False),
            nn.BatchNorm2d(WIDTH),
        )

    def forward(self, x):
        transformed = self.layers(x)
        if self.residual:
            transformed = transformed + x
        return torch.relu(transformed)


def build_model(residual):
    layers = [nn.Conv2d(3, WIDTH, 3, padding=1, bias=False), nn.BatchNorm2d(WIDTH), nn.ReLU()]
    for group in range(3):
        if group > 0:
            layers.append(nn.AvgPool2d(2))
        layers.extend([Block(residual), Block(residual)])
    layers.extend([nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(WIDTH, N_CLASSES)])
    return nn.Sequential(*layers)


def tensor_dataset(images, labels):
    return TensorDataset(
        torch.from_numpy(images).permute(0, 3, 1, 2).contiguous(),
        torch.from_numpy(labels.reshape(-1).astype(np.int64)),
    )


def load_data(path, per_class):
    rng = np.random.default_rng(SAMPLE_SEED)
    with np.load(path, allow_pickle=False) as source:
        labels = source["train_labels"].reshape(-1)
        selections = []
        for label in range(N_CLASSES):
            eligible = np.flatnonzero(labels == label)
            selections.append(rng.choice(eligible, size=min(per_class, len(eligible)), replace=False))
        indices = np.concatenate(selections)
        train = tensor_dataset(source["train_images"][indices], labels[indices])
        valid = tensor_dataset(source["val_images"], source["val_labels"])
        test = tensor_dataset(source["test_images"], source["test_labels"])
    return train, valid, test


def smoke_data():
    rng = np.random.default_rng(SAMPLE_SEED)
    splits = []
    for examples_per_class in [2, 1, 1]:
        labels = np.repeat(np.arange(N_CLASSES), examples_per_class)
        images = rng.integers(0, 256, (len(labels), 28, 28, 3), dtype=np.uint8)
        splits.append(tensor_dataset(images, labels))
    return splits


@torch.inference_mode()
def macro_f1(model, batches):
    model.eval()
    confusion = torch.zeros(N_CLASSES, N_CLASSES, dtype=torch.int64)
    for images, labels in batches:
        predictions = model(images.float().div_(255)).argmax(dim=1)
        encoded = labels * N_CLASSES + predictions
        confusion += torch.bincount(encoded, minlength=N_CLASSES**2).view(N_CLASSES, N_CLASSES)
    denominator = confusion.sum(0) + confusion.sum(1)
    return (2 * confusion.diag() / denominator.clamp_min(1)).mean().item()


def train_and_evaluate(seed, residual, train, valid_batches, test_batches, batch_size, epochs):
    # Reset both generators for each model so weights and minibatches match within a pair.
    torch.manual_seed(seed)
    shuffle_rng = torch.Generator().manual_seed(seed)
    batches = DataLoader(train, batch_size=batch_size, shuffle=True, generator=shuffle_rng)
    model = build_model(residual)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    loss_fn = nn.CrossEntropyLoss()
    best_score = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        for images, labels in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images.float().div_(255)), labels)
            loss.backward()
            optimizer.step()
        score = macro_f1(model, valid_batches)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return {
        "best_epoch": best_epoch,
        "validation_macro_f1": best_score,
        "test_macro_f1": macro_f1(model, test_batches),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/pathmnist.npz"))
    parser.add_argument("--output", type=Path, default=Path("results/comparison.json"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--train-per-class", type=int, default=900)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Test both models on tiny synthetic splits; print only.")
    args = parser.parse_args()
    if min(args.epochs, args.train_per_class, args.batch_size, args.threads) < 1:
        parser.error("Epochs, training samples per class, batch size, and threads must be positive.")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Each training seed should be unique.")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    if args.smoke:
        train, valid, test = smoke_data()
        epochs, seeds = 1, [0]
    else:
        if not args.data.is_file():
            parser.error(f"Cannot find {args.data}. Download PathMNIST before running the comparison.")
        train, valid, test = load_data(args.data, args.train_per_class)
        epochs, seeds = args.epochs, args.seeds
    valid_batches = DataLoader(valid, batch_size=args.batch_size)
    test_batches = DataLoader(test, batch_size=args.batch_size)

    pairs = []
    for seed in seeds:
        pair = {"seed": seed}
        for name, residual in [("resnet", True), ("plain_cnn", False)]:
            pair[name] = train_and_evaluate(seed, residual, train, valid_batches, test_batches, args.batch_size, epochs)
        pair["test_macro_f1_difference"] = pair["resnet"]["test_macro_f1"] - pair["plain_cnn"]["test_macro_f1"]
        pairs.append(pair)
    result = {
        "data": "synthetic smoke test" if args.smoke else "PathMNIST (28x28)",
        "split_sizes": {"train": len(train), "validation": len(valid), "test": len(test)},
        "epochs": epochs,
        "batch_size": args.batch_size,
        "seeds": seeds,
        "pairs": pairs,
        "mean_test_macro_f1_difference": float(np.mean([pair["test_macro_f1_difference"] for pair in pairs])),
    }
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    if not args.smoke:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
