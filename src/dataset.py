import os
import torch
from torchvision import transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Subset


def get_transforms(img_size=64):
    train_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    return train_transforms, val_transforms


def get_dataloaders(data_dir, img_size=64, batch_size=64, max_samples=None, seed=42, num_workers=0):
    train_transform, val_transform = get_transforms(img_size)

    train_dataset = datasets.ImageFolder(root=os.path.join(data_dir, "train"), transform=train_transform)
    val_dataset = datasets.ImageFolder(root=os.path.join(data_dir, "val"), transform=val_transform)

    if max_samples is not None:
        g = torch.Generator().manual_seed(seed)
        train_indices = torch.randperm(len(train_dataset), generator=g)[:max_samples]
        train_dataset = Subset(train_dataset, train_indices)

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
      train_dataset,
      batch_size=batch_size,
      shuffle=True,
      drop_last=True,
      num_workers=num_workers,
      pin_memory=pin_memory,
      persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers>0)  
    )

    return train_loader, val_loader


def denormalize(x):
    return (x.clamp(-1.0, 1.0) + 1.0) / 2.0

