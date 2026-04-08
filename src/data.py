import random
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, SubsetRandomSampler
from torchvision import transforms
from torchvision.datasets import CIFAR10, FashionMNIST, MNIST


class CombinedDataset(Dataset):
    """Combine MNIST with an out-of-distribution dataset."""

    def __init__(self, mnist: Optional[Dataset] = None, ood: Optional[Dataset] = None):
        self.mnist = mnist
        self.ood = ood
        self.len_mnist = len(self.mnist) if self.mnist is not None else 0
        self.len_ood = len(self.ood) if self.ood is not None else 0

    def __len__(self) -> int:
        return self.len_mnist + self.len_ood

    def __getitem__(self, idx: int):
        if idx < self.len_mnist:
            data, label = self.mnist[idx]
            return data, label
        ood_idx = idx - self.len_mnist
        data, _ = self.ood[ood_idx]
        return data, 10


def add_gaussian_noise(img: torch.Tensor, mean: float = 0.0, std: float = 0.1) -> torch.Tensor:
    noise = torch.randn_like(img) * std
    return img + noise


def _transforms() -> Tuple[transforms.Compose, transforms.Compose, transforms.Compose, transforms.Compose]:
    mnist_transform_train = transforms.Compose([
        transforms.RandomRotation(30, fill=(0,)),
        transforms.RandomAffine(degrees=10, translate=(0.12, 0.12), shear=12),
        transforms.RandomResizedCrop(28, scale=(0.85, 1.0)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Lambda(lambda img: add_gaussian_noise(img, mean=0, std=0.03)),
        transforms.Normalize([0.5], [0.5]),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.08), ratio=(0.5, 2.0), value=0),
    ])

    mnist_transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    cifar_transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    fashion_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    return mnist_transform_train, mnist_transform_test, cifar_transform, fashion_transform


def get_dataloaders(batch_size: int = 128, validation_portion: float = 0.2):
    """Create dataloaders used in the project."""
    mnist_t, mnist_test_t, cifar_t, fashion_t = _transforms()

    trainset = MNIST(root="./data", train=True, download=True, transform=mnist_t)
    testset = MNIST(root="./data", train=False, download=True, transform=mnist_test_t)
    test_cifar = CIFAR10(root="./data", train=False, download=True, transform=cifar_t)
    fashion_test = FashionMNIST(root="./data", train=False, download=True, transform=fashion_t)

    indices = np.random.permutation(len(trainset))
    num_val = int(len(trainset) * validation_portion)
    val_indices = indices[:num_val]
    train_indices = indices[num_val:]

    train_sampler = SubsetRandomSampler(train_indices)
    val_sampler = SubsetRandomSampler(val_indices)

    trainloader = DataLoader(trainset, batch_size=batch_size, sampler=train_sampler)
    valloader = DataLoader(trainset, batch_size=batch_size, sampler=val_sampler)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=4)

    random_indices = random.sample(range(len(test_cifar)), 1000)
    cifar_subset = Subset(test_cifar, random_indices)

    ood_loader = DataLoader(CombinedDataset(mnist=None, ood=cifar_subset), batch_size=batch_size, shuffle=False)
    osr_loader = DataLoader(CombinedDataset(mnist=testset, ood=cifar_subset), batch_size=batch_size, shuffle=False)
    fashion_loader = DataLoader(CombinedDataset(mnist=None, ood=fashion_test), batch_size=batch_size, shuffle=False)

    return trainloader, valloader, testloader, osr_loader, ood_loader, fashion_loader
