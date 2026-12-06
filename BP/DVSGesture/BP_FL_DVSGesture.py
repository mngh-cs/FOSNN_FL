
import os
import time
import copy
import csv
import warnings
import random
from typing import Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

import snntorch as snn
from snntorch import surrogate

from spikingjelly.datasets.dvs128_gesture import DVS128Gesture
from fvcore.nn import FlopCountAnalysis, parameter_count

warnings.filterwarnings("ignore")

SEED = 2222
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


beta           = 0.5
threshold      = 1.0
FRAMES_NUMBER  = 8
num_steps      = FRAMES_NUMBER
spike_grad     = surrogate.atan(alpha=2.0)

NUM_ROUNDS     = 50
LOCAL_EPOCHS   = 2
CLIENT_FRACTION = 1 / 3
DIRICHLET_ALPHA = 0.5          # default, overridden per experiment
NUM_CLASSES    = 11
INPUT_CHANNELS = 2
BATCH_SIZE     = 16
BASE_LR        = 0.002
MIN_LR         = 1e-5
WEIGHT_DECAY   = 5e-4
SPATIAL_SIZE   = 128

VAL_RATIO = 0.1

root = "./data/DVS128Gesture"


def time_jitter_dense(x: torch.Tensor, max_shift: int = 2) -> torch.Tensor:
    T = x.shape[0]
    shift = random.randint(-max_shift, max_shift)
    if shift == 0:
        return x
    out = torch.zeros_like(x)
    if shift > 0:
        out[shift:] = x[:T - shift]
    else:
        out[:T + shift] = x[-shift:]
    return out


def channel_jitter1d(x: torch.Tensor, sigma: float = 0.05) -> torch.Tensor:
    noise = torch.randn_like(x) * sigma
    return (x + noise).clamp(min=0.0)


class DVSAugment:
    def __init__(self, p_time_jitter=0.5, p_channel_jitter=0.5,
                 max_shift=2, channel_sigma=0.05):
        self.p_time_jitter = p_time_jitter
        self.p_channel_jitter = p_channel_jitter
        self.max_shift = max_shift
        self.channel_sigma = channel_sigma

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() < self.p_time_jitter:
            x = time_jitter_dense(x, self.max_shift)
        if random.random() < self.p_channel_jitter:
            x = channel_jitter1d(x, self.channel_sigma)
        return x


class FixedLengthDVS(Dataset):
    def __init__(self, base_dataset, T=FRAMES_NUMBER, spatial_size=SPATIAL_SIZE,
                 augment: Optional[DVSAugment] = None):
        self.base = base_dataset
        self.T = T
        self.spatial_size = spatial_size
        self.augment = augment

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]                     # (T', 2, 128, 128)

        if not isinstance(x, torch.Tensor):
            x = torch.from_numpy(x).float()
        else:
            x = x.float()

        t = x.shape[0]
        if t < self.T:
            pad = torch.zeros(self.T - t, *x.shape[1:], dtype=x.dtype)
            x = torch.cat([x, pad], dim=0)
        elif t > self.T:
            x = x[:self.T]

        if self.spatial_size is not None and self.spatial_size != 128:
            factor = 128 // self.spatial_size
            x = F.avg_pool2d(x, kernel_size=factor, stride=factor)

        if self.augment is not None:
            x = self.augment(x)

        return x, int(y)


def to_sequence_layout(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 4:
        x = x.unsqueeze(0)
    return x


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_flops_macs(model: nn.Module, batch_size: int = 1):
    model.eval()
    dummy = torch.randn(
        batch_size, FRAMES_NUMBER, INPUT_CHANNELS, SPATIAL_SIZE, SPATIAL_SIZE,
        device=next(model.parameters()).device
    )
    flops = FlopCountAnalysis(model, dummy)
    fwd_flops = flops.total()
    fwd_macs  = fwd_flops / 2
    bwd_macs  = 2 * fwd_macs
    total_macs = 3 * fwd_macs
    params = parameter_count(model)[""]
    return fwd_macs, bwd_macs, total_macs, params


class SpikingConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=5, stride=1, padding=2, beta=0.55):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.lif  = snn.Leaky(beta=beta, threshold=threshold,
                              spike_grad=spike_grad,
                              learn_beta=False, learn_threshold=False)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        mem = self.lif.init_leaky()
        spk_rec = []
        for t in range(T):
            cur = self.conv(x[:, t])
            spk, mem = self.lif(cur, mem)
            spk_rec.append(spk)
        y = torch.stack(spk_rec, dim=1)
        y = self.dropout(y)
        return y


class StandardSNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, beta=0.55):
        super().__init__()
        self.block1 = SpikingConvBlock(INPUT_CHANNELS, 100, 3, 2, 1, beta)
        self.block2 = SpikingConvBlock(100, 200, 3, 1, 1, beta)
        self.block3 = SpikingConvBlock(200, 400, 3, 2, 1, beta)
        self.block4 = SpikingConvBlock(400, 400, 3, 1, 1, beta)
        self.classifier = nn.Linear(400, num_classes)

    def _spatial_pool(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        x = F.avg_pool2d(x, kernel_size=2, stride=2)
        _, _, H2, W2 = x.shape
        return x.view(B, T, C, H2, W2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = to_sequence_layout(x)
        x = F.layer_norm(x, x.shape[2:])
        x = self.block1(x)
        x = self._spatial_pool(x)
        x = self.block2(x)
        x = self._spatial_pool(x)
        x = self.block3(x)
        x = self._spatial_pool(x)
        x = self.block4(x)
        out = x.mean(dim=(1, 3, 4))          # rate coding
        logits = self.classifier(out)
        return logits

def stratified_split(dataset, val_ratio=0.1, seed=SEED, num_classes=NUM_CLASSES):
    n = len(dataset)
    labels = np.array([dataset[i][1] for i in range(n)])
    rng = np.random.RandomState(seed)

    train_idx, val_idx = [], []
    for c in range(num_classes):
        cls_idx = np.where(labels == c)[0]
        rng.shuffle(cls_idx)
        n_val = max(1, int(round(len(cls_idx) * val_ratio)))
        val_idx.extend(cls_idx[:n_val].tolist())
        train_idx.extend(cls_idx[n_val:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def partition_data(dataset, num_clients, iid=True, alpha=0.5, seed=SEED, num_classes=11):
    n = len(dataset)
    indices = np.arange(n)
    np.random.seed(seed)

    if iid:
        np.random.shuffle(indices)
        splits = np.array_split(indices, num_clients)
        return [Subset(dataset, s.tolist()) for s in splits]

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


def get_dvs_dataloaders(num_clients, iid=True, batch_size=BATCH_SIZE, d_alpha=0.5,
                        root=root, frames_number=FRAMES_NUMBER, val_ratio=0.15):
    os.makedirs(root, exist_ok=True)

    full_train_set = DVS128Gesture(
        root=root, train=True, data_type="frame",
        frames_number=frames_number, split_by="number"
    )
    test_set = DVS128Gesture(
        root=root, train=False, data_type="frame",
        frames_number=frames_number, split_by="number"
    )

    print(f"DVS Gesture original train size: {len(full_train_set)}   test size: {len(test_set)}")

    train_idx, val_idx = stratified_split(full_train_set, val_ratio=val_ratio,
                                          seed=SEED, num_classes=NUM_CLASSES)
    print(f"After split → train: {len(train_idx)}   val: {len(val_idx)}")

    train_aug = DVSAugment(p_time_jitter=0.5, p_channel_jitter=0.3)

    train_base = Subset(full_train_set, train_idx)
    val_base   = Subset(full_train_set, val_idx)

    train_dataset = FixedLengthDVS(train_base, T=frames_number,
                                   spatial_size=SPATIAL_SIZE, augment=None)
    val_dataset   = FixedLengthDVS(val_base,   T=frames_number,
                                   spatial_size=SPATIAL_SIZE, augment=None)
    test_dataset  = FixedLengthDVS(test_set,   T=frames_number,
                                   spatial_size=SPATIAL_SIZE, augment=None)

    client_datasets = partition_data(
        train_dataset, num_clients, iid=iid,
        alpha=d_alpha, seed=SEED, num_classes=NUM_CLASSES
    )

    client_loaders = [
        DataLoader(ds, batch_size=batch_size, shuffle=True,
                   num_workers=0, pin_memory=True, drop_last=True)
        for ds in client_datasets
    ]
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=True, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=True, drop_last=False)

    client_sizes = [len(ds) for ds in client_datasets]
    return client_loaders, val_loader, test_loader, client_sizes

def fedavg_accumulate(global_model, client_state_dict, client_size,
                      total_size_so_far, accumulated):
    global_sd = global_model.state_dict()
    for key, value in client_state_dict.items():
        if value is None or not value.is_floating_point():
            continue
        if key not in global_sd or global_sd[key].shape != value.shape:
            continue
        if key not in accumulated:
            accumulated[key] = torch.zeros_like(value, dtype=torch.float32,
                                                device=value.device)
        accumulated[key] += value.float() * client_size
    return total_size_so_far + client_size


def fedavg_finalize(global_model, accumulated, total_size):
    global_dict = global_model.state_dict()
    for key, avg in accumulated.items():
        if key in global_dict and global_dict[key] is not None:
            if global_dict[key].shape == avg.shape:
                global_dict[key].copy_((avg / total_size).to(global_dict[key].dtype))
    global_model.load_state_dict(global_dict, strict=False)
    return global_model


def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total if total > 0 else 0.0


def cosine_lr(round_idx, total_rounds, base_lr=BASE_LR, min_lr=MIN_LR):
    if total_rounds <= 1:
        return base_lr
    progress = (round_idx - 1) / (total_rounds - 1)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + np.cos(np.pi * progress))


def local_update(model, dataloader, local_epochs, lr):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    total_correct = total_samples = 0
    for _ in range(local_epochs):
        for x, labels in dataloader:
            x, labels = x.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            pred = logits.argmax(dim=1)
            total_correct += (pred == labels).sum().item()
            total_samples += labels.size(0)

    train_acc = 100.0 * total_correct / total_samples if total_samples > 0 else 0.0

    peak_mem_mb = 0.0
    if torch.cuda.is_available():
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    return train_acc, peak_mem_mb

def run_fl_experiment(num_clients: int, iid: bool, d_alpha: float,
                      rounds: int = NUM_ROUNDS, local_epochs: int = LOCAL_EPOCHS):

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    setting = "IID" if iid else "NonIID"
    postfix = f"BP_FedAvg_DVS_C{num_clients}_{setting}_a{d_alpha}"
    info_csv = f"info_{postfix}.csv"

    if os.path.exists(info_csv):
        os.remove(info_csv)

    with open(info_csv, "w", newline="") as f:
        csv.writer(f).writerow([
            "round", "num_clients", "setting", "d_alpha",
            "train_acc", "val_acc", "test_acc",
            "best_val_acc", "test_at_best_val",
            "time", "lr",
            "params",
            "fwd_macs_G_B1", "bwd_macs_G_B1", "total_macs_G_B1",
            "avg_peak_gpu_mem_MB", "max_peak_gpu_mem_MB"
        ])

    print(f"\n{'='*70}")
    print(f"Starting Standard BP FedAvg | Clients={num_clients} | {setting} | α={d_alpha}")
    print(f"{'='*70}")

    client_loaders, val_loader, test_loader, client_sizes = get_dvs_dataloaders(
        num_clients, iid=iid, batch_size=BATCH_SIZE, d_alpha=d_alpha,
        root=root, frames_number=FRAMES_NUMBER, val_ratio=VAL_RATIO
    )

    global_model = StandardSNN(num_classes=NUM_CLASSES, beta=beta).to(device)

    n_params = count_parameters(global_model)
    fwd_macs, bwd_macs, total_macs, _ = count_flops_macs(global_model, batch_size=1)
    print(f"Params          : {n_params:,}")
    print(f"Forward MACs    : {fwd_macs/1e9:.3f} G")
    print(f"Backward MACs   : {bwd_macs/1e9:.3f} G")
    print(f"Total train step: {total_macs/1e9:.3f} G")

    best_val_acc = 0.0
    test_at_best_val = 0.0
    best_model_state = None

    for rnd in range(1, rounds + 1):
        t0 = time.time()

        num_selected = max(1, int(num_clients * CLIENT_FRACTION))
        selected = np.random.choice(num_clients, size=num_selected, replace=False).tolist()

        current_lr = cosine_lr(rnd, rounds)
        train_accs = []
        client_peak_mems = []

        accumulated = {}
        total_size = 0.0

        for cid in selected:
            client_model = copy.deepcopy(global_model)
            acc, peak_mem = local_update(
                client_model, client_loaders[cid],
                local_epochs=local_epochs, lr=current_lr
            )
            train_accs.append(acc)
            client_peak_mems.append(peak_mem)

            total_size = fedavg_accumulate(
                global_model, client_model.state_dict(),
                client_sizes[cid], total_size, accumulated
            )
            del client_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        global_model = fedavg_finalize(global_model, accumulated, total_size)

        avg_train = float(np.mean(train_accs)) if train_accs else 0.0
        val_acc   = evaluate(global_model, val_loader)
        test_acc  = evaluate(global_model, test_loader)
        elapsed   = time.time() - t0

        avg_peak_mem = float(np.mean(client_peak_mems)) if client_peak_mems else 0.0
        max_peak_mem = float(np.max(client_peak_mems)) if client_peak_mems else 0.0

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            test_at_best_val = test_acc
            best_model_state = copy.deepcopy(global_model.state_dict())

        with open(info_csv, "a", newline="") as f:
            csv.writer(f).writerow([
                rnd, num_clients, setting, d_alpha,
                avg_train, val_acc, test_acc,
                best_val_acc, test_at_best_val,
                elapsed, current_lr,
                n_params,
                fwd_macs / 1e9, bwd_macs / 1e9, total_macs / 1e9,
                avg_peak_mem, max_peak_mem
            ])

        print(f"Round {rnd:03d} | Clients={num_selected}/{num_clients} {setting} α={d_alpha} | "
              f"Train {avg_train:.2f}% | Val {val_acc:.2f}% | Test {test_acc:.2f}% | "
              f"BestVal {best_val_acc:.2f}% (Test@BestVal {test_at_best_val:.2f}%) | "
              f"LR {current_lr:.6f} | Time {elapsed:.1f}s | "
              f"PeakGPU {avg_peak_mem:.1f}/{max_peak_mem:.1f} MB")

    if best_model_state is not None:
        global_model.load_state_dict(best_model_state)

    print(f"Finished {postfix}")
    print(f"  Best validation accuracy : {best_val_acc:.2f}%")
    print(f"  Test accuracy at best val: {test_at_best_val:.2f}%")
    return best_val_acc, test_at_best_val


if __name__ == "__main__":
    client_list     = [3, 15]
    dirichlet_list  = [0.1, 0.5, 1.0]
    settings        = [True, False]          # IID and Non-IID

    results_summary = []
    for n_clients in client_list:
        for iid_flag in settings:
            for alpha in dirichlet_list:
                # Skip redundant α values for the IID case
                if iid_flag and alpha != 0.5:
                    continue
                best_val, test_at_best = run_fl_experiment(
                    n_clients,
                    iid=iid_flag,
                    d_alpha=alpha,
                    rounds=NUM_ROUNDS,
                    local_epochs=LOCAL_EPOCHS
                )
                results_summary.append(
                    (n_clients, "IID" if iid_flag else "NonIID", alpha,
                     best_val, test_at_best)
                )

    print("\n" + "=" * 60)
    print("FINAL SUMMARY (Standard BP FedAvg – DVS-Gesture)")
    print("Model selection performed on held-out validation set (10 %)")
    print("=" * 60)
    for n, s, a, bv, ta in results_summary:
        print(f"Clients={n:2d} | {s:6s} | α={a} | "
              f"Best Val = {bv:.2f}% | Test@BestVal = {ta:.2f}%")
    print("All federated experiments completed successfully!")