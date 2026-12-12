import medmnist
from medmnist import INFO
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as T


def get_dataset_info(dataset_flag: str):
    """Return metadata (n_channels, n_classes, task) for a MedMNIST2D dataset."""
    if dataset_flag not in INFO:
        available = ", ".join(sorted(INFO.keys()))
        raise ValueError(f"Unknown MedMNIST dataset '{dataset_flag}'. Available: {available}")
    info = INFO[dataset_flag]
    return info["n_channels"], len(info["label"]), info["task"]


def get_loader(
    dataset_flag: str,
    batch_size: int = 128,
    num_workers: int = 2,
    return_task: bool = False,
):
    """
    Universal MedMNIST 2D Loader.
    Applies spatial augmentations BEFORE ToTensor/Normalize so rotated borders
    are filled with black (0) rather than mid-gray in normalized space.
    """
    n_channels, n_classes, task = get_dataset_info(dataset_flag)
    info = INFO[dataset_flag]
    DataClass = getattr(medmnist, info["python_class"])

    mean = [0.5] * n_channels
    std = [0.5] * n_channels

    transform_train = T.Compose(
        [
            T.RandomHorizontalFlip(),
            T.RandomRotation(10),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )

    transform_eval = T.Compose(
        [
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )

    train_ds = DataClass(split="train", transform=transform_train, download=True)
    val_ds = DataClass(split="val", transform=transform_eval, download=True)
    test_ds = DataClass(split="test", transform=transform_eval, download=True)

    pin_memory = torch.cuda.is_available()
    loaders = {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
    }

    if return_task:
        return loaders, n_channels, n_classes, task
    return loaders, n_channels, n_classes
