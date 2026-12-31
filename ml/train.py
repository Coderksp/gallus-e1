"""Train a small image classifier on poultry droppings and export it to ONNX.

Expected data layout (one folder per class):
    data/healthy/*.jpg
    data/cocci/*.jpg
    data/salmo/*.jpg
    data/ncd/*.jpg

Usage:
    python ml/train.py --data data --epochs 15
"""
import argparse
import json
import random
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

CLASSES = ["cocci", "healthy", "ncd", "salmo"]
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}
SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def find_images(root):
    """Return {class index: [image paths]}, failing if a class is empty."""
    found = {}
    for index, name in enumerate(CLASSES):
        folder = Path(root) / name
        paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_TYPES)
        if len(paths) < 3:
            raise SystemExit(f"Need at least 3 images in {folder}, found {len(paths)}")
        found[index] = paths
    return found


def split(found, seed):
    """Split each class 70/15/15 so rare classes appear in every set."""
    rng = random.Random(seed)
    train, val, test = [], [], []
    for label, paths in found.items():
        paths = list(paths)
        rng.shuffle(paths)
        n = max(1, int(len(paths) * 0.15))
        test += [(p, label) for p in paths[:n]]
        val += [(p, label) for p in paths[n : 2 * n]]
        train += [(p, label) for p in paths[2 * n :]]
    return train, val, test


class Droppings(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        with Image.open(path) as image:
            return self.transform(ImageOps.exif_transpose(image).convert("RGB")), label


def evaluate(model, loader, device):
    """Return a confusion matrix: rows are true classes, columns predictions."""
    matrix = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            predicted = model(images.to(device)).argmax(1).cpu()
            for truth, guess in zip(labels, predicted):
                matrix[truth, guess] += 1
    return matrix


def recalls(matrix):
    """Share of each true class that the model caught."""
    return (matrix.diag() / matrix.sum(1).clamp(min=1)).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="models")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Resize to a square, as the API does, so both see images the same way.
    plain = transforms.Compose([
        transforms.Resize((SIZE, SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    augmented = transforms.Compose([
        transforms.RandomResizedCrop(SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        # Keep colour changes small: colour is a real symptom here.
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    found = find_images(args.data)
    train, val, test = split(found, args.seed)
    print(f"train {len(train)} | val {len(val)} | test {len(test)} | {device}")

    def loader(items, transform, shuffle=False):
        return DataLoader(Droppings(items, transform), args.batch_size,
                          shuffle=shuffle, num_workers=args.workers)

    train_loader = loader(train, augmented, shuffle=True)
    val_loader, test_loader = loader(val, plain), loader(test, plain)

    weights = None if args.no_pretrained else models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(CLASSES))
    if args.no_pretrained:
        # MobileNet updates its batch-norm averages very slowly. From scratch on
        # a small dataset they never settle, and evaluation gives one class only.
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.momentum = 0.1
    model.to(device)

    # Rare classes (Newcastle has the fewest images) get a larger weight.
    counts = torch.tensor([sum(1 for _, y in train if y == c) for c in range(len(CLASSES))])
    class_weights = (counts.sum() / (len(CLASSES) * counts)).float().to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "best.pt"
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(labels)
        score = sum(recalls(evaluate(model, val_loader, device))) / len(CLASSES)
        print(f"epoch {epoch}: loss {total / len(train):.3f} | val mean recall {score:.3f}")
        if score > best:
            best = score
            torch.save(model.state_dict(), checkpoint)

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    matrix = evaluate(model, test_loader, device)
    per_class = dict(zip(CLASSES, recalls(matrix)))
    metrics = {
        "test_images": len(test),
        "accuracy": (matrix.diag().sum() / matrix.sum()).item(),
        "recall": per_class,
        "classes": CLASSES,
        "confusion_matrix": matrix.tolist(),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    model.eval().cpu()
    torch.onnx.export(model, (torch.zeros(1, 3, SIZE, SIZE),), str(out / "model.onnx"),
                      input_names=["image"], output_names=["logits"],
                      dynamo=True, external_data=False)
    print(f"Saved {out / 'model.onnx'}")


if __name__ == "__main__":
    main()
