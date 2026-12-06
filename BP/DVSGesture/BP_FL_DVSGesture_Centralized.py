import os
import time
import csv
import warnings
import random
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split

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

beta          = 0.5
threshold     = 1.0
FRAMES_NUMBER = 8
num_steps     = FRAMES_NUMBER
spike_grad    = surrogate.atan(alpha=2.0)

NUM_EPOCHS        = 100
NUM_CLASSES       = 11
INPUT_CHANNELS    = 2
BATCH_SIZE        = 16
BASE_LR           = 0.002
MIN_LR            = 1e-5
WEIGHT_DECAY      = 5e-4
SPATIAL_SIZE      = 128                 
VAL_RATIO         = 0.15               

root = "./data/DVS128Gesture"

class FixedLengthDVS(Dataset):
    def __init__(self, base_dataset, T=FRAMES_NUMBER, spatial_size=SPATIAL_SIZE):
        self.base = base_dataset
        self.T = T
        self.spatial_size = spatial_size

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

        out = x.mean(dim=(1, 3, 4))
        logits = self.classifier(out)
        return logits


def get_dvs_dataloaders(batch_size=BATCH_SIZE, root=root, frames_number=FRAMES_NUMBER):
    os.makedirs(root, exist_ok=True)

    full_train_set = DVS128Gesture(
        root=root, train=True, data_type="frame",
        frames_number=frames_number, split_by="number"
    )
    test_set = DVS128Gesture(
        root=root, train=False, data_type="frame",
        frames_number=frames_number, split_by="number"
    )

    n_total = len(full_train_set)
    n_val   = int(VAL_RATIO * n_total)
    n_train = n_total - n_val
    generator = torch.Generator().manual_seed(SEED)
    train_subset, val_subset = random_split(
        full_train_set, [n_train, n_val], generator=generator
    )

    print(f"DVS Gesture | train: {n_train}  val: {n_val}  test: {len(test_set)}")

    train_dataset = FixedLengthDVS(train_subset, T=frames_number, spatial_size=SPATIAL_SIZE)
    val_dataset   = FixedLengthDVS(val_subset,   T=frames_number, spatial_size=SPATIAL_SIZE)
    test_dataset  = FixedLengthDVS(test_set,     T=frames_number, spatial_size=SPATIAL_SIZE)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=True, drop_last=False)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=True, drop_last=False)
    return train_loader, val_loader, test_loader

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

def cosine_lr(epoch, total_epochs, base_lr=BASE_LR, min_lr=MIN_LR):
    if total_epochs <= 1:
        return base_lr
    progress = (epoch - 1) / (total_epochs - 1)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + np.cos(np.pi * progress))

def run_centralized(epochs: int = NUM_EPOCHS):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    info_csv = "info_BP_Centralized_DVS.csv"
    if os.path.exists(info_csv):
        os.remove(info_csv)

    with open(info_csv, "w", newline="") as f:
        csv.writer(f).writerow([
            "epoch", "val_acc", "test_acc", "train_acc", "time",
            "best_val_acc", "best_test_acc", "lr",
            "params",
            "fwd_macs_G_B1", "bwd_macs_G_B1", "total_macs_G_B1",
            "peak_gpu_mem_MB"
        ])

    print(f"\n{'='*70}")
    print(f"Starting Centralized BP | DVS128 Gesture (val split = {VAL_RATIO*100:.0f}%)")
    print(f"{'='*70}")

    train_loader, val_loader, test_loader = get_dvs_dataloaders()

    model = StandardSNN(num_classes=NUM_CLASSES, beta=beta).to(device)

    n_params = count_parameters(model)
    fwd_macs, bwd_macs, total_macs, n_params = count_flops_macs(model, batch_size=1)
    print(f"Params          : {n_params:,}")
    print(f"Forward MACs    : {fwd_macs/1e9:.3f} G")
    print(f"Backward MACs   : {bwd_macs/1e9:.3f} G  (2× forward)")
    print(f"Total train step: {total_macs/1e9:.3f} G  (3× forward)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_val_acc  = 0.0
    best_test_acc = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        current_lr = cosine_lr(epoch, epochs)

        for param_group in optimizer.param_groups:
            param_group['lr'] = current_lr

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        model.train()
        total_correct = total_samples = 0

        for x, labels in train_loader:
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

        val_acc  = evaluate(model, val_loader)
        test_acc = evaluate(model, test_loader)
        elapsed  = time.time() - t0


        if val_acc > best_val_acc:
            best_val_acc  = val_acc
            best_test_acc = test_acc

        with open(info_csv, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, val_acc, test_acc, train_acc, elapsed,
                best_val_acc, best_test_acc, current_lr,
                n_params,
                fwd_macs/1e9, bwd_macs/1e9, total_macs/1e9,
                peak_mem_mb
            ])

        print(f"Epoch {epoch:03d} | Train {train_acc:.2f}% | "
              f"Val {val_acc:.2f}% | Test {test_acc:.2f}% | "
              f"BestVal {best_val_acc:.2f}% → BestTest {best_test_acc:.2f}% | "
              f"LR {current_lr:.6f} | Time {elapsed:.1f}s | Peak GPU {peak_mem_mb:.1f} MB")

    print(f"\nFinished.")
    print(f"Best validation accuracy : {best_val_acc:.2f}%")
    print(f"Corresponding test accuracy: {best_test_acc:.2f}%")
    return best_test_acc

if __name__ == "__main__":
    best = run_centralized(epochs=NUM_EPOCHS)
    print(f"\nCentralized Best Test Acc (selected by Val) = {best:.2f}%")
    print("Centralized training completed successfully!")