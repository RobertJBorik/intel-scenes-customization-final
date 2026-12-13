import random, numpy as np, torch
from collections import Counter
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms as T
from sklearn.model_selection import train_test_split

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

def set_seed(seed=42, deterministic=True):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic  # deterministic is slower

def eval_tf():
    return T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])

def aug_tf():
    return T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0)), T.RandomHorizontalFlip(),
                      T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), T.Normalize(MEAN, STD)])

def build_datasets(train_dir, test_dir, aug=False, val_frac=0.1, seed=42):
    full_train = datasets.ImageFolder(train_dir, transform=aug_tf() if aug else eval_tf())
    full_val = datasets.ImageFolder(train_dir, transform=eval_tf())  # val never gets augmentation
    targets = np.array(full_train.targets)
    tr_idx, va_idx = train_test_split(np.arange(len(targets)), test_size=val_frac,
                                      stratify=targets, random_state=seed)
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tf())
    return Subset(full_train, tr_idx), Subset(full_val, va_idx), test_ds, full_train.classes

def class_counts(ds, classes):
    t = [ds.dataset.targets[i] for i in ds.indices] if isinstance(ds, Subset) else ds.targets
    c = Counter(t)
    return {classes[k]: c[k] for k in range(len(classes))}

def make_loaders(train_ds, val_ds, test_ds, bs=64, num_workers=2, seed=42):
    g = torch.Generator(); g.manual_seed(seed)
    def winit(worker_id):
        s = seed + worker_id; np.random.seed(s); random.seed(s)
    kw = dict(num_workers=num_workers, pin_memory=True, worker_init_fn=winit,
              persistent_workers=num_workers > 0)
    return (DataLoader(train_ds, bs, shuffle=True, generator=g, drop_last=True, **kw),
            DataLoader(val_ds, bs * 2, shuffle=False, **kw),
            DataLoader(test_ds, bs * 2, shuffle=False, **kw))
