from typing import List, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader

from .combinedLoss import SpecialLoss


def create_triplets(img, labels, embeddings, device):
    anchors, positives, negatives = [], [], []
    unique_labels = labels.unique()
    for label in unique_labels:
        label_mask = labels == label
        non_label_mask = ~label_mask
        positive_embeddings = embeddings[label_mask]
        negative_embeddings = embeddings[non_label_mask]
        for anchor in positive_embeddings:
            positives.append(positive_embeddings[torch.randint(0, len(positive_embeddings), (1,))])
            negatives.append(negative_embeddings[torch.randint(0, len(negative_embeddings), (1,))])
            anchors.append(anchor)
    anchors = torch.stack(anchors).to(device)
    positives = torch.stack(positives).squeeze().to(device)
    negatives = torch.stack(negatives).squeeze().to(device)
    return anchors, positives, negatives


def train_model(
    model: nn.Module,
    trainloader: DataLoader,
    valloader: DataLoader,
    loss_fn: SpecialLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int = 10,
) -> Tuple[List[float], List[float]]:
    train_losses = []
    val_losses = []

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for img, labels in trainloader:
            optimizer.zero_grad()
            img = img.to(device)
            labels = labels.to(device)
            recon, preds, embeddings = model(img)
            anchors, positives, negatives = create_triplets(img, labels, embeddings, device)
            loss = loss_fn(img, labels, recon, preds, anchors, positives, negatives)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(trainloader)
        train_losses.append(avg_loss)

        val_loss = 0.0
        with torch.no_grad():
            for img, labels in valloader:
                img = img.to(device)
                labels = labels.to(device)
                recon, preds, embeddings = model(img)
                anchors, positives, negatives = create_triplets(img, labels, embeddings, device)
                loss = loss_fn(img, labels, recon, preds, anchors, positives, negatives)
                val_loss += loss.item()
        avg_val_loss = val_loss / len(valloader)
        val_losses.append(avg_val_loss)
        print(f"Epoch {epoch+1}/{epochs}, Validation Loss: {avg_val_loss:.4f}")
    return train_losses, val_losses


def get_accuracy(model: nn.Module, dataloader: DataLoader, device: torch.device, th: float = 0.045):
    correct = 0
    total = 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            preds = model(images, th=th, eval_mode=True)
            all_preds += preds.tolist()
            all_labels += labels.tolist()
            total += labels.size(0)
            correct += (preds == labels).sum().item()
    accuracy = 100.0 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")
    return all_preds, all_labels
