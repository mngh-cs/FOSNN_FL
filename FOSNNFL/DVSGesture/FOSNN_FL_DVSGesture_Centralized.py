import time
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split
import csv
import warnings
import snntorch as snn
from snntorch import surrogate
import numpy as np
import random
from typing import Optional

from spikingjelly.datasets.dvs128_gesture import DVS128Gesture
from fvcore.nn import FlopCountAnalysis, parameter_count

if torch.cuda.is_available():
    torch.cuda.empty_cache()

root = './data/DVS128Gesture'

warnings.filterwarnings("ignore")

torch.manual_seed(2222)
np.random.seed(2222)
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

beta = 0.3
threshold = 1.0
FRAMES_NUMBER = 8
num_steps = FRAMES_NUMBER
spike_grad = surrogate.atan(alpha=2)
partition_alpha = 1.0

NUM_EPOCHS = 100
BATCH_SIZE = 16

NUM_CLASSES = 11
INPUT_CHANNELS = 2
H, W = 128, 128
SPATIAL_SIZE = 128

VAL_RATIO = 0.1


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
    fwd_macs = fwd_flops / 2
    bwd_macs = 1 * fwd_macs
    total_macs = 2 * fwd_macs
    params = parameter_count(model)[""]
    return fwd_macs, bwd_macs, total_macs, params


class DVSAugment:
    def __init__(self,
                 p_time_jitter=0.5,
                 p_channel_jitter=0.3,
                 max_shift=2,
                 channel_sigma=0.05):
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
        x, y = self.base[idx]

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

        if self.spatial_size is not None:
            factor = 128 // self.spatial_size
            x = F.avg_pool2d(x, kernel_size=factor, stride=factor)

        if self.augment is not None:
            x = self.augment(x)

        return x, int(y)


def to_sequence_layout(x):
    if x.dim() == 4:          # (T, C, H, W)
        x = x.unsqueeze(0)
    return x


def get_beta(depth, total_layers=4, schedule="linear_inverted"):
    beta_max = 0.7
    beta_min = 0.5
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
                 bias=False, num_class=NUM_CLASSES, dropout=0.15, beta=0.55):
        super().__init__()
        self.num_class = num_class
        self.out_channels = out_channels
        self.num_steps = num_steps
        self.beta = beta

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.lif = snn.Leaky(beta=beta, threshold=threshold, spike_grad=spike_grad,
                             learn_beta=False, learn_threshold=False)
        self.dropout = nn.Dropout(dropout)

        self.class_channel_weights = nn.Parameter(
            torch.ones(out_channels, num_class, num_steps) * 0.5
        )

        self.current_weights = None
        self.epoch = 0

    def update_epoch(self, epoch):
        self.epoch = epoch

    def forward(self, x):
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

        return y, g_goodness


class TinySNN(nn.Module):
    def __init__(self, in_channels=INPUT_CHANNELS, num_class=NUM_CLASSES, dropout=0.1,
                 learning_rate=0.002, weight_decay=5e-4):
        super().__init__()
        self.num_class = num_class
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.register_buffer('start_layer', torch.tensor(1, dtype=torch.int))
        self.register_buffer('end_layer', torch.tensor(4, dtype=torch.int))

        self.layers = nn.ModuleList([
            SpikingCWConv(INPUT_CHANNELS, 100, 3, 2, 1,
                                 num_class=num_class, dropout=dropout, beta=get_beta(0)),

            nn.Sequential(
                SpikingCWConv(100, 200, 3, 1, 1,
                                     num_class=num_class, dropout=dropout, beta=get_beta(1))
            ),

            nn.Sequential(
                SpikingCWConv(200, 400, 3, 2, 1,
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
        if hasattr(cw, 'current_weights'):
            cw.current_weights = None

    def _get_cwconv(self, layer):
        if isinstance(layer, SpikingCWConv):
            return layer
        for m in layer.modules():
            if isinstance(m, SpikingCWConv):
                return m
        return None

    def _spatial_pool(self, x, kernel_size=2, stride=2):
        B, T, C, H, W = x.shape
        if H < kernel_size or W < kernel_size:
            return x
        x = x.view(B * T, C, H, W)
        x = F.avg_pool2d(x, kernel_size=kernel_size, stride=stride)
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

            x = y.detach() if self.training else y

        return g_cls

    def train_one_epoch(self, dataloader, epoch):
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        total_correct = total_samples = 0

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        self.train()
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
                y, g = cw(x)

                loss = criterion(g, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(layer.parameters(), 1.0)
                self.optimizers[i].step()

                pred = g.argmax(dim=1)
                total_correct += (pred == labels).sum().item()
                total_samples += labels.size(0)

                x = y.detach()
                del y, g, loss
                self._free_layer_temps(layer)

        train_acc = 100.0 * total_correct / total_samples if total_samples > 0 else 0.0

        peak_mem_mb = 0.0
        if torch.cuda.is_available():
            peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

        return train_acc, peak_mem_mb


def get_dvs_dataloaders(batch_size=16, frames_number=FRAMES_NUMBER, root=root, val_ratio=0.1):
    os.makedirs(root, exist_ok=True)

    train_set = DVS128Gesture(
        root=root,
        train=True,
        data_type='frame',
        frames_number=frames_number,
        split_by='number'
    )
    test_set = DVS128Gesture(
        root=root,
        train=False,
        data_type='frame',
        frames_number=frames_number,
        split_by='number'
    )

    print(f"DVS Gesture original train size: {len(train_set)}   test size: {len(test_set)}")
    print(f"Number of classes: 11  (expected {NUM_CLASSES})")

    train_size = int((1.0 - VAL_RATIO) * len(train_set))
    val_size = len(train_set) - train_size
    generator = torch.Generator().manual_seed(2222)
    train_subset, val_subset = random_split(train_set, [train_size, val_size], generator=generator)

    print(f"After split → Train: {len(train_subset)}   Val: {len(val_subset)}   Test: {len(test_set)}")

    train_dataset = FixedLengthDVS(train_subset, T=frames_number,
                                   spatial_size=SPATIAL_SIZE, augment=None)
    val_dataset = FixedLengthDVS(val_subset, T=frames_number,
                                 spatial_size=SPATIAL_SIZE, augment=None)
    test_dataset = FixedLengthDVS(test_set, T=frames_number,
                                  spatial_size=SPATIAL_SIZE, augment=None)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=16, shuffle=False,
        num_workers=0, pin_memory=True, drop_last=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=16, shuffle=False,
        num_workers=0, pin_memory=True, drop_last=False
    )
    return train_loader, val_loader, test_loader


def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            x = to_sequence_layout(x)
            g = model(x)
            pred = g.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total if total > 0 else 0.0


def cosine_lr(epoch, total_epochs, base_lr=0.002, min_lr=1e-4):
    if total_epochs <= 1:
        return base_lr
    progress = (epoch - 1) / (total_epochs - 1)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + np.cos(np.pi * progress))


def run_centralized_experiment(epochs=NUM_EPOCHS):
    torch.manual_seed(2222)
    np.random.seed(2222)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2222)

    postfix = f"FOSNNFL_Centralized_DVS"
    info_csv = f"info_{postfix}.csv"

    if os.path.exists(info_csv):
        os.remove(info_csv)

    with open(info_csv, 'w', newline='') as f:
        csv.writer(f).writerow([
            "epoch", "train_acc", "val_acc", "test_acc", "time", "best_val_acc", "best_test_acc",
            "params",
            "fwd_macs_G_B1", "bwd_macs_G_B1", "total_macs_G_B1",
            "peak_gpu_mem_MB"
        ])

    print(f"\n{'='*70}")
    print(f"Starting Centralized Training | DVS-Gesture | Epochs={epochs}")
    print(f"Model selection based on best validation accuracy (10% of train)")
    print(f"{'='*70}")

    train_loader, val_loader, test_loader = get_dvs_dataloaders(
        batch_size=BATCH_SIZE,
        frames_number=FRAMES_NUMBER,
        root=root,
        val_ratio=0.1
    )

    model = TinySNN(
        in_channels=INPUT_CHANNELS,
        num_class=NUM_CLASSES,
        dropout=0.15,
        learning_rate=0.002,
        weight_decay=5e-4
    ).to(device)

    n_params = count_parameters(model)
    fwd_macs, bwd_macs, total_macs, n_params = count_flops_macs(model, batch_size=1)

    print(f"Params                 : {n_params:,}")
    print(f"Forward MACs           : {fwd_macs/1e9:.3f} G")
    print(f"Layer-wise Backward    : {bwd_macs/1e9:.3f} G  (≈1× forward)")
    print(f"Total training step    : {total_macs/1e9:.3f} G  (≈2× forward)")

    best_val_acc = 0.0
    best_test_acc = 0.0
    best_model_state = None

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        current_lr = cosine_lr(epoch, total_epochs=epochs, base_lr=0.002, min_lr=1e-4)
        for opt in model.optimizers:
            for pg in opt.param_groups:
                pg['lr'] = current_lr

        for layer in model.layers:
            cw = model._get_cwconv(layer)
            if cw is not None:
                cw.update_epoch(epoch)

        train_acc, peak_mem = model.train_one_epoch(train_loader, epoch)

        val_acc = evaluate(model, val_loader)
        test_acc = evaluate(model, test_loader)
        elapsed = time.time() - t0

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_test_acc = test_acc
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        with open(info_csv, 'a', newline='') as f:
            csv.writer(f).writerow([
                epoch, train_acc, val_acc, test_acc, elapsed, best_val_acc, best_test_acc,
                n_params,
                fwd_macs / 1e9,
                bwd_macs / 1e9,
                total_macs / 1e9,
                peak_mem
            ])

        print(f"Epoch {epoch:03d} | "
              f"Train {train_acc:.2f}% | Val {val_acc:.2f}% | Test {test_acc:.2f}% | "
              f"BestVal {best_val_acc:.2f}% | BestTest {best_test_acc:.2f}% | "
              f"LR {current_lr:.6f} | Time {elapsed:.1f}s | "
              f"Peak GPU RAM {peak_mem:.1f} MB")


    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        final_test_acc = evaluate(model, test_loader)
        print(f"\nRestored best-validation model. Confirmed test accuracy: {final_test_acc:.2f}%")
        best_test_acc = final_test_acc

    print(f"\nFinished {postfix}.")
    print(f"Best Validation Accuracy : {best_val_acc:.2f}%")
    print(f"Corresponding Test Accuracy: {best_test_acc:.2f}%")
    return best_val_acc, best_test_acc


if __name__ == '__main__':
    best_val, best_test = run_centralized_experiment(epochs=NUM_EPOCHS)
    print("\n" + "="*50)
    print("FINAL RESULT (Centralized DVS-Gesture)")
    print("="*50)
    print(f"Best Val Acc  = {best_val:.2f}%")
    print(f"Best Test Acc = {best_test:.2f}%   (selected by best validation)")
    print("Centralized training completed successfully!")