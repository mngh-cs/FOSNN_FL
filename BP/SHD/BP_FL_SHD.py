import os
import time
import copy
import csv
import warnings
import random
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

import snntorch as snn
from snntorch import surrogate

import tonic
import tonic.transforms as transforms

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


beta          = 0.8
threshold     = 1.0
num_steps     = 10
spike_grad    = surrogate.atan(alpha=2.0)

NUM_ROUNDS        = 15
LOCAL_EPOCHS      = 10
CLIENT_FRACTION   = 1/3
NUM_CLASSES       = 20
INPUT_CHANNELS    = 1
BATCH_SIZE        = 64
BASE_LR           = 0.002
MIN_LR            = 1e-4
WEIGHT_DECAY      = 5e-4
VAL_RATIO         = 0.1         

class TensorDataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


def to_sequence_layout(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 2:
        x = x.unsqueeze(0)
    if x.dim() == 3:
        x = x.unsqueeze(2).unsqueeze(3)
    return x


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_flops_macs(model: nn.Module, batch_size: int = 1):
    model.eval()
    dummy = torch.randn(
        batch_size, num_steps, INPUT_CHANNELS, 1, 700,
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

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, C, H, W = x.shape
        mem = self.lif.init_leaky()
        spk_rec = []
        for t in range(T):
            cur = self.conv(x[:, t])
            spk, mem = self.lif(cur, mem)
            spk_rec.append(spk)
        y = torch.stack(spk_rec, dim=1)
        y = self.dropout(y)
        return y, mem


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
        out_h = max(1, H // 2)
        out_w = max(1, W // 2)
        x = F.adaptive_avg_pool2d(x, (out_h, out_w))
        _, _, H2, W2 = x.shape
        return x.view(B, T, C, H2, W2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = to_sequence_layout(x)
        x = F.layer_norm(x, x.shape[2:])
        x, _ = self.block1(x)
        x = self._spatial_pool(x)
        x, _ = self.block2(x)
        x = self._spatial_pool(x)
        x, _ = self.block3(x)
        x = self._spatial_pool(x)
        x, _ = self.block4(x)
        out = x.mean(dim=(1, 3, 4))
        logits = self.classifier(out)
        return logits

def stratified_split_indices(labels: np.ndarray, val_ratio: float, seed: int, num_classes: int):
    rng = np.random.RandomState(seed)
    train_idx, val_idx = [], []
    for c in range(num_classes):
        class_idx = np.where(labels == c)[0]
        rng.shuffle(class_idx)
        n_val = max(1, int(round(len(class_idx) * val_ratio)))
        val_idx.extend(class_idx[:n_val].tolist())
        train_idx.extend(class_idx[n_val:].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return np.array(train_idx), np.array(val_idx)


def partition_data(dataset, num_clients, iid=True, alpha=0.5, seed=SEED, num_classes=20):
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


def get_shd_dataloaders(num_clients, iid=True, batch_size=BATCH_SIZE, d_alpha=0.5,
                        n_time_bins=num_steps):
    sensor_size = tonic.datasets.SHD.sensor_size
    frame_transform = transforms.Compose([
        transforms.ToFrame(sensor_size=sensor_size, n_time_bins=n_time_bins),
    ])

    train_set = tonic.datasets.SHD(save_to="./data", train=True,  transform=frame_transform)
    test_set  = tonic.datasets.SHD(save_to="./data", train=False, transform=frame_transform)

    train_loader_full = DataLoader(train_set, batch_size=len(train_set), shuffle=False)
    test_loader_full  = DataLoader(test_set,  batch_size=len(test_set),  shuffle=False)

    train_x, train_y = next(iter(train_loader_full))
    test_x,  test_y  = next(iter(test_loader_full))

    train_x = train_x.view(train_x.size(0), train_x.size(1), -1).float()
    test_x  = test_x.view(test_x.size(0),  test_x.size(1),  -1).float()
    train_y = train_y.long()
    test_y  = test_y.long()

    print(f"SHD original train_x shape: {train_x.shape}   test_x shape: {test_x.shape}")

    labels_np = train_y.cpu().numpy()
    train_idx, val_idx = stratified_split_indices(
        labels_np, VAL_RATIO, SEED, NUM_CLASSES
    )

    val_x   = train_x[val_idx]
    val_y   = train_y[val_idx]
    train_x = train_x[train_idx]
    train_y = train_y[train_idx]

    print(f"After split → train: {train_x.shape[0]}  |  val: {val_x.shape[0]}  |  test: {test_x.shape[0]}")

    train_dataset = TensorDataset(train_x, train_y)
    val_dataset   = TensorDataset(val_x,   val_y)
    test_dataset  = TensorDataset(test_x,  test_y)

    client_datasets = partition_data(
        train_dataset, num_clients, iid=iid,
        alpha=d_alpha, seed=SEED, num_classes=NUM_CLASSES
    )

    client_loaders = [
        DataLoader(ds, batch_size=batch_size, shuffle=True,
                   num_workers=0, pin_memory=True)
        for ds in client_datasets
    ]

    val_loader  = DataLoader(val_dataset,  batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=True)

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
    return 100.0 * correct / total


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
    postfix = f"BP_FedAvg_SHD_C{num_clients}_{setting}_a{d_alpha}"
    info_csv = f"info_{postfix}.csv"

    if os.path.exists(info_csv):
        os.remove(info_csv)

    with open(info_csv, "w", newline="") as f:
        csv.writer(f).writerow([
            "round", "num_clients", "setting", "d_alpha",
            "val_acc", "test_acc", "avg_train_acc",
            "time", "best_val_acc", "best_test_acc_at_best_val", "lr",
            "params",
            "fwd_macs_G_B1", "bwd_macs_G_B1", "total_macs_G_B1",
            "avg_peak_gpu_mem_MB", "max_peak_gpu_mem_MB"
        ])

    print(f"\n{'='*70}")
    print(f"Starting Standard BP FedAvg | Clients={num_clients} | {setting} | α={d_alpha} | SHD")
    print(f"{'='*70}")

    client_loaders, val_loader, test_loader, client_sizes = get_shd_dataloaders(
        num_clients, iid=iid, batch_size=BATCH_SIZE, d_alpha=d_alpha,
        n_time_bins=num_steps
    )

    global_model = StandardSNN(num_classes=NUM_CLASSES, beta=beta).to(device)

    n_params = count_parameters(global_model)
    fwd_macs, bwd_macs, total_macs, n_params = count_flops_macs(global_model, batch_size=1)

    print(f"Params              : {n_params:,}")
    print(f"Forward MACs        : {fwd_macs/1e9:.3f} G")
    print(f"Backward MACs       : {bwd_macs/1e9:.3f} G  (≈2× forward)")
    print(f"Total training step : {total_macs/1e9:.3f} G  (≈3× forward)")

    best_val_acc = 0.0
    best_test_acc_at_best_val = 0.0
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
                client_model,
                client_loaders[cid],
                local_epochs=local_epochs,
                lr=current_lr
            )
            train_accs.append(acc)
            client_peak_mems.append(peak_mem)

            total_size = fedavg_accumulate(
                global_model,
                client_model.state_dict(),
                client_sizes[cid],
                total_size,
                accumulated
            )

            del client_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        global_model = fedavg_finalize(global_model, accumulated, total_size)

        avg_peak_mem = float(np.mean(client_peak_mems)) if client_peak_mems else 0.0
        max_peak_mem = float(np.max(client_peak_mems)) if client_peak_mems else 0.0

        val_acc  = evaluate(global_model, val_loader)
        test_acc = evaluate(global_model, test_loader)
        avg_train = float(np.mean(train_accs))
        elapsed = time.time() - t0

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_test_acc_at_best_val = test_acc
            best_model_state = copy.deepcopy(global_model.state_dict())
            torch.save(best_model_state,
                       f"BP_FedAvg_C{num_clients}_{setting}_a{d_alpha}_SHD_best_val.pth")

        with open(info_csv, "a", newline="") as f:
            csv.writer(f).writerow([
                rnd, num_clients, setting, d_alpha,
                val_acc, test_acc, avg_train,
                elapsed, best_val_acc, best_test_acc_at_best_val, current_lr,
                n_params,
                fwd_macs / 1e9,
                bwd_macs / 1e9,
                total_macs / 1e9,
                avg_peak_mem, max_peak_mem
            ])

        print(f"Round {rnd:03d} | Clients={num_selected}of{num_clients} {setting} | "
              f"Train {avg_train:.2f}% | Val {val_acc:.2f}% | Test {test_acc:.2f}% | "
              f"BestVal {best_val_acc:.2f}% → Test@BestVal {best_test_acc_at_best_val:.2f}% | "
              f"LR {current_lr:.6f} | Time {elapsed:.1f}s | "
              f"Peak GPU (avg/max) {avg_peak_mem:.1f}/{max_peak_mem:.1f} MB")

    torch.save(global_model.state_dict(),
               f"BP_FedAvg_C{num_clients}_{setting}_a{d_alpha}_SHD_final.pth")

    print(f"\nFinished {postfix}")
    print(f"Best validation accuracy : {best_val_acc:.2f}%")
    print(f"Test accuracy at best val: {best_test_acc_at_best_val:.2f}%")
    return best_val_acc, best_test_acc_at_best_val


if __name__ == "__main__":
    client_list = [3, 15]
    dirichlet_list = [0.1, 0.5, 1.0]
    settings = [True, False]         

    results_summary = []
    for n_clients in client_list:
        for iid_flag in settings:
            for alpha in dirichlet_list:
                if iid_flag == True and alpha != 0.5:
                    continue
                else:
                    best_val, test_at_best = run_fl_experiment(
                        n_clients,
                        iid=iid_flag,
                        d_alpha=alpha,
                        rounds=NUM_ROUNDS,
                        local_epochs=LOCAL_EPOCHS
                    )
                    results_summary.append(
                        (n_clients, "IID" if iid_flag else "NonIID", alpha, best_val, test_at_best)
                    )

    print("\n" + "=" * 70)
    print("FINAL SUMMARY (Standard BP FedAvg – SHD)")
    print("=" * 70)
    for n, s, a, best_val, test_acc in results_summary:
        print(f"Clients={n:2d} | {s:6s} | α={a} | Best Val Acc = {best_val:.2f}% | "
              f"Test Acc @ Best Val = {test_acc:.2f}%")
    print("All federated experiments completed successfully!")