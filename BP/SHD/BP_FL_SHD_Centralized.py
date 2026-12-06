import os
import time
import csv
import warnings
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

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

NUM_EPOCHS        = 100
NUM_CLASSES       = 20
INPUT_CHANNELS    = 1
BATCH_SIZE        = 64
BASE_LR           = 0.002
MIN_LR            = 1e-4
WEIGHT_DECAY      = 5e-4
VAL_RATIO         = 0.15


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

    def forward(self, x: torch.Tensor):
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


def get_shd_dataloaders(batch_size=BATCH_SIZE, n_time_bins=num_steps, val_ratio=VAL_RATIO):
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

    n = train_x.size(0)
    n_val = int(round(val_ratio * n))
    g = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(n, generator=g)
    val_idx   = indices[:n_val]
    train_idx = indices[n_val:]

    train_x_split = train_x[train_idx]
    train_y_split = train_y[train_idx]
    val_x         = train_x[val_idx]
    val_y         = train_y[val_idx]

    print(f"SHD train_x shape: {train_x_split.shape}   "
          f"val_x shape: {val_x.shape}   test_x shape: {test_x.shape}")

    train_dataset = TensorDataset(train_x_split, train_y_split)
    val_dataset   = TensorDataset(val_x, val_y)
    test_dataset  = TensorDataset(test_x, test_y)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=True)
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
    return 100.0 * correct / total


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

    info_csv = "info_BP_Centralized_SHD.csv"
    if os.path.exists(info_csv):
        os.remove(info_csv)

    with open(info_csv, "w", newline="") as f:
        csv.writer(f).writerow([
            "epoch", "train_acc", "val_acc", "best_val_acc",
            "test_acc", "test_acc_of_best_val",
            "lr", "time", "params",
            "fwd_macs_G_B1", "bwd_macs_G_B1", "total_macs_G_B1",
            "peak_gpu_mem_MB"
        ])

    print(f"\n{'='*70}")
    print(f"Starting Centralized BPTT | SHD | {epochs} epochs")
    print(f"Validation ratio: {VAL_RATIO*100:.0f}% of original training set")
    print(f"{'='*70}")

    train_loader, val_loader, test_loader = get_shd_dataloaders()

    model = StandardSNN(num_classes=NUM_CLASSES, beta=beta).to(device)
    best_val_acc = 0.0
    best_model_path = "BP_Centralized_SHD_best.pth"
    best_test_acc = 0.0        

    n_params = count_parameters(model)
    fwd_macs, bwd_macs, total_macs, n_params = count_flops_macs(model, batch_size=1)

    print(f"Params              : {n_params:,}")
    print(f"Forward MACs        : {fwd_macs/1e9:.3f} G")
    print(f"Backward MACs       : {bwd_macs/1e9:.3f} G")
    print(f"Total training step : {total_macs/1e9:.3f} G")

    optimizer = torch.optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        current_lr = cosine_lr(epoch, epochs)

        for g in optimizer.param_groups:
            g["lr"] = current_lr

        model.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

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

        val_acc = evaluate(model, val_loader)

        test_acc = evaluate(model, test_loader)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            best_test_acc = test_acc         

        elapsed = time.time() - t0

        with open(info_csv, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, train_acc, val_acc, best_val_acc,
                test_acc, best_test_acc,
                current_lr, elapsed, n_params,
                fwd_macs / 1e9, bwd_macs / 1e9, total_macs / 1e9,
                peak_mem_mb
            ])

        print(f"Epoch {epoch:03d} | Train {train_acc:.2f}% | Val {val_acc:.2f}% | "
              f"BestVal {best_val_acc:.2f}% | "
              f"Test {test_acc:.2f}% | Test(BestVal) {best_test_acc:.2f}% | "
              f"LR {current_lr:.6f} | Time {elapsed:.1f}s | Peak GPU {peak_mem_mb:.1f} MB")

    model.load_state_dict(torch.load(best_model_path, map_location=device))
    final_test_acc = evaluate(model, test_loader)

    torch.save(model.state_dict(), "BP_Centralized_SHD_final.pth")
    print(f"\nFinished.")
    print(f"Best validation accuracy : {best_val_acc:.2f}%")
    print(f"Final test accuracy      : {final_test_acc:.2f}%  (model selected by best val)")
    return final_test_acc

if __name__ == "__main__":
    best = run_centralized(epochs=NUM_EPOCHS)
    print(f"\nFinal test accuracy (best-val model) = {best:.2f}%")