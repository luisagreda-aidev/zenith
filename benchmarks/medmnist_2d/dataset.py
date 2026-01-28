import medmnist
from medmnist import INFO
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as T

def get_loader(dataset_flag, batch_size=128, num_workers=2):
    """
    Universal MedMNIST 2D Loader.
    Automatically downloads and formats the data.
    """
    info = INFO[dataset_flag]
    DataClass = getattr(medmnist, info['python_class'])
    
    # Preprocessing: Tensor + Normalización
    transform_train = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[.5], std=[.5]),
        T.RandomHorizontalFlip(),
        T.RandomRotation(10)
    ])
    
    transform_eval = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[.5], std=[.5])
    ])
    
    # Download & Load
    train_ds = DataClass(split='train', transform=transform_train, download=True)
    val_ds = DataClass(split='val', transform=transform_eval, download=True)
    test_ds = DataClass(split='test', transform=transform_eval, download=True)
    
    loaders = {
        'train': DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        'val': DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        'test': DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    }
    
    return loaders, info['n_channels'], len(info['label'])
