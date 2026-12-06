import time
import os
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import csv
import warnings
import snntorch as snn
from snntorch import surrogate
import numpy as np
import random
from typing import Tuple
import tonic
import tonic.transforms as transforms
from fvcore.nn import FlopCountAnalysis, parameter_count

warnings.filterwarnings("ignore")

torch.manual_seed(2222)
np.random.seed(2222)
random.seed(2222)
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

if torch.cuda.is_available():
    torch.cuda.empty_cache()

beta = 0.5
threshold = 1.0
num_steps = 10
spike_grad = surrogate.atan(alpha=2)
partition_alpha = 1.0

NUM_EPOCHS = 100
BATCH_SIZE = 64
VAL_RATIO = 0.15

NUM_CLASSES = 20
INPUT_CHANNELS = 1
H, W = 1, 700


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
    fwd_macs = fwd_flops / 2
    bwd_macs = fwd_macs
    total_macs = 2 * fwd_macs
    params = parameter_count(model)[""]
    return fwd_macs, bwd_macs, total_macs, params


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


def get_beta(depth, total_layers=4, schedule="linear_inverted"):
    beta_max = 0.8
    beta_min = 0.7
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
        self.epoch = 0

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
        for attr in ['current_weights']:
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

    def train_one_epoch(self, dataloader):
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        total_correct = total_samples = 0
        peak_mem_mb = 0.0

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
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            del x, labels
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if torch.cuda.is_available():
            peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

        train_acc = 100.0 * total_correct / total_samples if total_samples > 0 else 0.0
        return train_acc, peak_mem_mb


def get_shd_dataloaders(batch_size=64, n_time_bins=num_steps, use_aug=False, val_ratio=VAL_RATIO, seed=2222):
    sensor_size = tonic.datasets.SHD.sensor_size

    frame_transform = transforms.Compose([
        transforms.ToFrame(sensor_size=sensor_size, n_time_bins=n_time_bins),
    ])

    train_set = tonic.datasets.SHD(save_to='./data', train=True, transform=frame_transform)
    test_set = tonic.datasets.SHD(save_to='./data', train=False, transform=frame_transform)

    train_loader_full = DataLoader(train_set, batch_size=len(train_set), shuffle=False)
    test_loader_full = DataLoader(test_set, batch_size=len(test_set), shuffle=False)

    train_x, train_y = next(iter(train_loader_full))
    test_x, test_y = next(iter(test_loader_full))

    train_x = train_x.view(train_x.size(0), train_x.size(1), -1).float()
    test_x = test_x.view(test_x.size(0), test_x.size(1), -1).float()
    train_y = train_y.long()
    test_y = test_y.long()

    print(f"SHD train_x shape: {train_x.shape}   test_x shape: {test_x.shape}")

    n_total = len(train_y)
    n_val = int(n_total * val_ratio)
    
    train_idx, val_idx = [], []
    for c in range(NUM_CLASSES):
        c_idx = np.where(train_y.numpy() == c)[0]
        np.random.shuffle(c_idx)
        n_val = max(1, int(val_ratio * len(c_idx)))
        val_idx.extend(c_idx[:n_val].tolist())
        train_idx.extend(c_idx[n_val:].tolist())

    np.random.shuffle(train_idx)
    np.random.shuffle(val_idx)

    val_x, val_y = train_x[val_idx], train_y[val_idx]
    train_x, train_y = train_x[train_idx], train_y[train_idx]

    print(f"After split -> train: {len(train_y)}, val: {len(val_y)}, test: {len(test_y)}")

    train_dataset = TensorDataset(train_x, train_y)
    val_dataset = TensorDataset(val_x, val_y)
    test_dataset = TensorDataset(test_x, test_y)

    if use_aug:
        aug = SHDAugment(
            max_time_shift=2,
            max_channel_shift=20,
            drop_prob=0.1,
            noise_std=0.0,
            p=0.8,
        )
        train_dataset = AugmentedTensorDataset(train_dataset, aug)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=True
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


def cosine_lr(epoch_idx, total_epochs, base_lr=0.002, min_lr=1e-4):
    if total_epochs <= 1:
        return base_lr
    progress = (epoch_idx - 1) / (total_epochs - 1)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + np.cos(np.pi * progress))


def run_centralized_experiment(epochs=NUM_EPOCHS):
    torch.manual_seed(2222)
    np.random.seed(2222)
    random.seed(2222)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2222)

    postfix = "FOSNNFL_Centralized_SHD"
    info_csv = f"info_{postfix}.csv"

    if os.path.exists(info_csv):
        os.remove(info_csv)

    with open(info_csv, "w", newline="") as f:
        csv.writer(f).writerow([
            "epoch", "val_acc", "test_acc", "train_acc", "time",
            "best_val_acc", "lr",
            "params",
            "fwd_macs_G_B1", "bwd_macs_G_B1", "total_macs_G_B1",
            "peak_gpu_mem_MB"
        ])

    print(f"\n{'='*70}")
    print(f"Starting Centralized Training | SHD | Epochs={epochs} | Val ratio={VAL_RATIO}")
    print(f"{'='*70}")

    train_loader, val_loader, test_loader = get_shd_dataloaders(
        batch_size=BATCH_SIZE, n_time_bins=num_steps, use_aug=False, val_ratio=VAL_RATIO
    )

    model = TinySNN(
        in_channels=INPUT_CHANNELS,
        num_class=NUM_CLASSES,
        dropout=0.15,
        learning_rate=0.002,
        weight_decay=5e-4,
        epochs=epochs,
        tau=0.07,
    ).to(device)

    n_params = count_parameters(model)
    fwd_macs, bwd_macs, total_macs, n_params = count_flops_macs(model, batch_size=1)

    print(f"Params                 : {n_params:,}")
    print(f"Forward MACs           : {fwd_macs/1e9:.3f} G")
    print(f"Layer-wise Backward    : {bwd_macs/1e9:.3f} G")
    print(f"Total training step    : {total_macs/1e9:.3f} G")

    best_val_acc = 0.0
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

        train_acc, peak_mem = model.train_one_epoch(train_loader)

        val_acc = evaluate(model, val_loader)
        test_acc = evaluate(model, test_loader)
        elapsed = time.time() - t0

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = copy.deepcopy(model.state_dict())

        with open(info_csv, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, val_acc, test_acc, train_acc, elapsed,
                best_val_acc, current_lr,
                n_params,
                fwd_macs / 1e9,
                bwd_macs / 1e9,
                total_macs / 1e9,
                peak_mem
            ])

        print(f"Epoch {epoch:03d} | Train {train_acc:.2f}% | Val {val_acc:.2f}% | "
              f"Test {test_acc:.2f}% | BestVal {best_val_acc:.2f}% | "
              f"LR {current_lr:.6f} | Time {elapsed:.1f}s | Peak GPU RAM {peak_mem:.1f} MB")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    final_test_acc = evaluate(model, test_loader)

    print(f"\nFinished {postfix}")
    print(f"Best validation accuracy : {best_val_acc:.2f}%")
    print(f"Final test accuracy (best-val checkpoint) : {final_test_acc:.2f}%")
    return best_val_acc, final_test_acc


if __name__ == "__main__":
    best_val, final_test = run_centralized_experiment(epochs=NUM_EPOCHS)

    print("\n" + "=" * 60)
    print("FINAL RESULT (Centralized – SHD with validation)")
    print("=" * 60)
    print(f"Best Val Acc  = {best_val:.2f}%")
    print(f"Final Test Acc (best-val ckpt) = {final_test:.2f}%")
    print("Centralized experiment completed successfully!")