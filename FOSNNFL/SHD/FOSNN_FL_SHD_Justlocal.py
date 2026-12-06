import time
import os
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, Dataset
import csv
import warnings
import snntorch as snn
from snntorch import surrogate
import pandas as pd
import numpy as np
from collections import defaultdict
import random
from typing import Optional, Tuple

import tonic
import tonic.transforms as transforms
from tonic import DiskCachedDataset

from fvcore.nn import FlopCountAnalysis, parameter_count

warnings.filterwarnings("ignore")

torch.manual_seed(2222)
np.random.seed(2222)
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

if torch.cuda.is_available():
    torch.cuda.empty_cache()

beta = 0.55
threshold = 1.0
num_steps = 10
spike_grad = surrogate.atan(alpha=2)
partition_alpha = 1.0

LOCAL_EPOCHS = 200         
DIRICHLET_ALPHA = 0.5
BATCH_SIZE = 64

NUM_CLASSES = 20
INPUT_CHANNELS = 1
H, W = 1, 700

class SHDAugment:
    def __init__(
        self,
        max_time_shift=2,
        max_channel_shift=20,
        drop_prob=0.1,
        noise_std=0.0,
        p=0.7,
    ):
        self.max_time_shift = max_time_shift
        self.max_channel_shift = max_channel_shift
        self.drop_prob = drop_prob
        self.noise_std = noise_std
        self.p = p

    def __call__(self, x):
        if torch.rand(1).item() > self.p:
            return x
        if self.max_channel_shift > 0:
            shift_c = int(torch.randint(-self.max_channel_shift, self.max_channel_shift + 1, (1,)).item())
            if shift_c != 0:
                x = torch.roll(x, shifts=shift_c, dims=1)
        return x


class TensorDataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


class AugmentedTensorDataset(Dataset):
    def __init__(self, base_dataset, augment: SHDAugment):
        self.base = base_dataset
        self.augment = augment

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        x = self.augment(x.clone())
        return x, y


def to_sequence_layout(x):
    if x.dim() == 2:
        x = x.unsqueeze(0)
    if x.dim() == 3:
        x = x.unsqueeze(2).unsqueeze(3)
    return x


def get_beta(depth, total_layers=9, schedule="linear_inverted"):
    beta_max = 0.90
    beta_min = 0.55
    if schedule == "linear_inverted":
        return beta_min + (beta_max - beta_min) * (depth / max(total_layers - 1, 1))
    elif schedule == "linear":
        return beta_max - (beta_max - beta_min) * (depth / max(total_layers - 1, 1))
    elif schedule == "exponential":
        gamma = 0.92
        return beta_max * (gamma ** depth)
    else:
        raise ValueError(f"Unknown β schedule: {schedule}")


class SpikingCWConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 bias=False, num_class=NUM_CLASSES, dropout=0.1, embed_dim=400, beta=0.55):
        super().__init__()
        self.num_class = num_class
        self.out_channels = out_channels
        self.num_steps = num_steps
        self.embed_dim = embed_dim
        self.beta = beta

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.lif = snn.Leaky(beta=beta, threshold=threshold, spike_grad=spike_grad,
                             learn_beta=False, learn_threshold=False)
        self.dropout = nn.Dropout(dropout)

        self.class_channel_weights = nn.Parameter(
            torch.ones(out_channels, num_class, num_steps) * 0.5
        )

        self.current_weights = None
        self.current_ortho_loss = None
        self.epoch = 0
        self.r0 = 1.2
        self.alpha = 0.15

    def update_epoch(self, epoch):
        self.epoch = epoch

    def forward(self, x, label_dict=None, labels=None, return_reg=False, tau=0.07):
        B, T, C_in, H, W = x.shape

        w = self.class_channel_weights
        if w.shape[-1] != T:
            C, Ncls, Told = w.shape
            w_flat = w.permute(2, 0, 1).reshape(1, 1, Told, C * Ncls)
            w_flat = w_flat.permute(0, 3, 1, 2)
            w_flat = F.interpolate(w_flat, size=(1, T), mode='bilinear', align_corners=False)
            w = w_flat.squeeze(2).permute(0, 2, 1).reshape(C, Ncls, T)

        mem = self.lif.init_leaky()
        spk_rec = []
        mem_rec = []

        for t in range(T):
            cur = self.conv(x[:, t])
            spk, mem = self.lif(cur, mem)
            spk_rec.append(spk)
            mem_rec.append(mem)

        y = torch.stack(spk_rec, dim=1)
        y = self.dropout(y)
        y = F.layer_norm(y, y.shape[2:])

        f_ts = [
            0.9 * mem_t.mean(dim=[2, 3]) + 0.1 * (mem_t.amax(dim=[2, 3]) - mem_t.amin(dim=[2, 3]))
            for mem_t in mem_rec
        ]

        temperature = 1.0
        weights = F.softmax(w / temperature, dim=1)
        self.current_weights = weights.detach().cpu()

        g_goodness = torch.zeros(B, self.num_class, device=x.device)
        for t, f_t in enumerate(f_ts):
            g_goodness += f_t @ weights[:, :, t]

        if return_reg:
            ent = -torch.sum(weights * torch.log(weights + 1e-10), dim=1).mean()
            loss_ent = 1e-4 * ent
            return y, g_goodness, loss_ent
        else:
            return y, g_goodness


class TinySNN(nn.Module):
    def __init__(self, in_channels=INPUT_CHANNELS, num_class=NUM_CLASSES, dropout=0.1,
                 learning_rate=0.002, weight_decay=5e-4, epochs=150,
                 tau=0.07):
        super().__init__()
        self.num_class = num_class
        self.tau = tau
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.register_buffer('start_layer', torch.tensor(1, dtype=torch.int))
        self.register_buffer('end_layer', torch.tensor(4, dtype=torch.int))

        self.layers = nn.ModuleList([
            SpikingCWConv(INPUT_CHANNELS, 100, 3, 1, 1,
                                 num_class=num_class, dropout=dropout, beta=get_beta(0)),
            nn.Sequential(
                SpikingCWConv(100, 200, 3, 1, 1,
                                     num_class=num_class, dropout=dropout, beta=get_beta(1))
            ),
            nn.Sequential(
                SpikingCWConv(200, 400, 3, 1, 1,
                                     num_class=num_class, dropout=dropout, beta=get_beta(2))
            ),
            nn.Sequential(
                SpikingCWConv(400, 400, 3, 1, 1,
                                     num_class=num_class, dropout=dropout, beta=get_beta(3))
            ),
        ])
        self._build_optimizers()

    def _build_optimizers(self):
        self.optimizers = [
            torch.optim.AdamW(lyr.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
            for lyr in self.layers
        ]

    def _free_layer_temps(self, layer):
        cw = self._get_cwconv(layer)
        if cw is None:
            return
        for attr in ['current_weights', 'current_ortho_loss']:
            if hasattr(cw, attr):
                setattr(cw, attr, None)

    def _get_cwconv(self, layer):
        if isinstance(layer, SpikingCWConv):
            return layer
        for m in layer.modules():
            if isinstance(m, SpikingCWConv):
                return m
        return None

    def _spatial_pool(self, x, kernel_size=2, stride=2):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        out_h = max(1, H // stride)
        out_w = max(1, W // stride)
        x = F.adaptive_avg_pool2d(x, (out_h, out_w))
        _, _, H2, W2 = x.shape
        return x.view(B, T, C, H2, W2)

    def forward(self, x):
        g_cls = None
        x = F.layer_norm(x, x.shape[2:])

        for i, layer in enumerate(self.layers):
            if i > self.end_layer:
                break
            if i >= 1:
                x = self._spatial_pool(x)

            cw = self._get_cwconv(layer)
            y, g = cw(x)

            if self.start_layer < i <= self.end_layer:
                g_cls = g_cls + g if g_cls is not None else g
            elif i == self.start_layer:
                g_cls = g

            x = y
        return g_cls

    def local_update(self, dataloader, local_epochs=1):
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        total_correct = total_samples = 0

        for epoch in range(local_epochs):
            for x, labels in dataloader:
                x, labels = x.to(device), labels.to(device)
                x = to_sequence_layout(x)
                x = F.layer_norm(x, x.shape[2:])

                for i, layer in enumerate(self.layers):
                    if i > self.end_layer:
                        break
                    self.optimizers[i].zero_grad()

                    if i >= 1:
                        x = self._spatial_pool(x)

                    cw = self._get_cwconv(layer)
                    y, g, reg_loss = cw(
                        x, 0, labels, return_reg=True,
                        tau=self.tau
                    )

                    loss = criterion(g, labels)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(layer.parameters(), 1.0)
                    self.optimizers[i].step()

                    pred = g.argmax(dim=1)
                    total_correct += (pred == labels).sum().item()
                    total_samples += labels.size(0)

                    x = y.detach()
                    del y, g, reg_loss, loss
                    self._free_layer_temps(layer)

                del x, labels
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        train_acc = 100.0 * total_correct / total_samples if total_samples > 0 else 0.0
        peak_mem_mb = 0.0
        if torch.cuda.is_available():
            peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        return train_acc, peak_mem_mb



def partition_data(dataset, num_clients, iid=True, alpha=0.5, seed=2222, num_classes=20):
    n = len(dataset)
    indices = np.arange(n)
    np.random.seed(seed)

    if iid:
        np.random.shuffle(indices)
        split = np.array_split(indices, num_clients)
        return [Subset(dataset, s.tolist()) for s in split]

    labels = np.array([dataset[i][1] for i in range(n)])
    class_indices = [np.where(labels == c)[0] for c in range(num_classes)]
    client_indices = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        np.random.shuffle(class_indices[c])
        proportions = np.random.dirichlet([alpha] * num_clients)
        proportions = (np.cumsum(proportions) * len(class_indices[c])).astype(int)[:-1]
        splits = np.split(class_indices[c], proportions)
        for i, s in enumerate(splits):
            client_indices[i].extend(s.tolist())

    for i in range(num_clients):
        np.random.shuffle(client_indices[i])
    return [Subset(dataset, idxs) for idxs in client_indices]


def get_shd_dataloaders(num_clients, iid=True, batch_size=128, d_alpha=0.5, seed=2222,
                        n_time_bins=num_steps, use_aug=True):
    sensor_size = tonic.datasets.SHD.sensor_size

    frame_transform = transforms.Compose([
        transforms.ToFrame(sensor_size=sensor_size, n_time_bins=n_time_bins),
    ])

    train_set = tonic.datasets.SHD(save_to='./data', train=True,  transform=frame_transform)
    test_set  = tonic.datasets.SHD(save_to='./data', train=False, transform=frame_transform)

    train_loader_full = DataLoader(train_set, batch_size=len(train_set), shuffle=False)
    test_loader_full  = DataLoader(test_set,  batch_size=len(test_set),  shuffle=False)

    train_x, train_y = next(iter(train_loader_full))
    test_x,  test_y  = next(iter(test_loader_full))

    train_x = train_x.view(train_x.size(0), train_x.size(1), -1).float()
    test_x  = test_x.view(test_x.size(0),  test_x.size(1),  -1).float()
    train_y = train_y.long()
    test_y  = test_y.long()

    print(f"SHD train_x shape: {train_x.shape}   test_x shape: {test_x.shape}")

    train_dataset = TensorDataset(train_x, train_y)
    test_dataset  = TensorDataset(test_x,  test_y)

    client_datasets = partition_data(train_dataset, num_clients, iid=iid,
                                     alpha=d_alpha, seed=seed, num_classes=NUM_CLASSES)

    aug = SHDAugment(
        max_time_shift=2,
        max_channel_shift=20,
        drop_prob=0.1,
        noise_std=0.0,
        p=0.8,
    ) if use_aug else None

    client_loaders = []
    for ds in client_datasets:
        if use_aug and aug is not None:
            ds = AugmentedTensorDataset(ds, aug)
        client_loaders.append(
            DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
        )

    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=True)
    client_sizes = [len(ds) for ds in client_datasets]
    return client_loaders, test_loader, client_sizes


def evaluate(model, test_loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            x = to_sequence_layout(x)
            g = model(x)
            pred = g.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total


def cosine_lr(epoch, total_epochs, base_lr=0.002, min_lr=1e-4):
    if total_epochs <= 1:
        return base_lr
    progress = (epoch - 1) / (total_epochs - 1)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + np.cos(np.pi * progress))


def run_local_only_experiment(num_clients, iid, d_alpha, local_epochs=LOCAL_EPOCHS):
    torch.manual_seed(2222)
    np.random.seed(2222)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2222)

    setting = "IID" if iid else "NonIID"
    postfix = f"LocalOnly_SHD_C{num_clients}_{setting}_a{d_alpha}"
    info_csv = f"info_{postfix}.csv"

    if os.path.exists(info_csv):
        os.remove(info_csv)

    with open(info_csv, "w", newline="") as f:
        csv.writer(f).writerow([
            "client_id", "num_clients", "setting", "d_alpha",
            "train_acc", "test_acc", "local_epochs", "time_s", "peak_gpu_mem_MB"
        ])

    print(f"\n{'='*70}")
    print(f"Pure Local Training | Clients={num_clients} | {setting} | α={d_alpha} | SHD")
    print(f"{'='*70}")

    client_loaders, test_loader, client_sizes = get_shd_dataloaders(
        num_clients, iid=iid, batch_size=BATCH_SIZE, d_alpha=d_alpha,
        n_time_bins=num_steps, use_aug=True
    )

    test_accs = []
    train_accs = []
    times = []
    peak_mems = []

    for cid in range(num_clients):
        t0 = time.time()
        print(f"\n--- Client {cid}/{num_clients-1}  (size={client_sizes[cid]}) ---")

        model = TinySNN(
            in_channels=INPUT_CHANNELS,
            num_class=NUM_CLASSES,
            dropout=0.1,
            learning_rate=0.002,
            weight_decay=5e-4,
            epochs=local_epochs,
            tau=0.07,
        ).to(device)

        for opt in model.optimizers:
            for pg in opt.param_groups:
                pg['lr'] = 0.002  

        for ep in range(1, local_epochs + 1):
            current_lr = cosine_lr(ep, local_epochs, base_lr=0.002, min_lr=1e-4)
            for opt in model.optimizers:
                for pg in opt.param_groups:
                    pg['lr'] = current_lr

            train_acc, peak_mem = model.local_update(
                client_loaders[cid], local_epochs=1
            )

        test_acc = evaluate(model, test_loader)
        elapsed = time.time() - t0

        test_accs.append(test_acc)
        train_accs.append(train_acc)
        times.append(elapsed)
        peak_mems.append(peak_mem)

        print(f"Client {cid:02d} | Train {train_acc:.2f}% | Test {test_acc:.2f}% | "
              f"Time {elapsed:.1f}s | Peak GPU {peak_mem:.1f} MB")

        with open(info_csv, "a", newline="") as f:
            csv.writer(f).writerow([
                cid, num_clients, setting, d_alpha,
                train_acc, test_acc, local_epochs, elapsed, peak_mem
            ])

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        import gc
        gc.collect()

    mean_test = float(np.mean(test_accs))
    std_test  = float(np.std(test_accs))
    mean_train = float(np.mean(train_accs))

    print(f"\n{'='*70}")
    print(f"FINISHED  {postfix}")
    print(f"Mean Test Acc  : {mean_test:.2f}%  ± {std_test:.2f}")
    print(f"Mean Train Acc : {mean_train:.2f}%")
    print(f"Individual test accs: {[f'{a:.2f}' for a in test_accs]}")
    print(f"{'='*70}\n")

    with open(info_csv, "a", newline="") as f:
        csv.writer(f).writerow([
            "MEAN", num_clients, setting, d_alpha,
            mean_train, mean_test, local_epochs, np.mean(times), np.mean(peak_mems)
        ])

    return mean_test, std_test, test_accs


if __name__ == "__main__":
    client_list = [3, 15]
    dirichlet_list = [0.5]
    settings = [True, False]          # IID and Non-IID

    results_summary = []

    for n_clients in client_list:
        for iid_flag in settings:
            for alpha in dirichlet_list:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                mean_acc, std_acc, _ = run_local_only_experiment(
                    n_clients,
                    iid=iid_flag,
                    d_alpha=alpha,
                    local_epochs=LOCAL_EPOCHS
                )
                results_summary.append(
                    (n_clients, "IID" if iid_flag else "NonIID", alpha, mean_acc, std_acc)
                )

    print("\n" + "=" * 60)
    print("FINAL SUMMARY – Pure Local Training (no communication)")
    print("=" * 60)
    for n, s, a, mean, std in results_summary:
        print(f"Clients={n:2d} | {s:6s} | α={a} | Mean Test Acc = {mean:.2f}% ± {std:.2f}")
    print("All local-only experiments completed successfully!")