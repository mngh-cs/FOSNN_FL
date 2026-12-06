import time
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, Dataset, random_split
import csv
import warnings
import snntorch as snn
from snntorch import surrogate
import numpy as np
import random
from typing import Optional, Tuple

from spikingjelly.datasets.dvs128_gesture import DVS128Gesture
from fvcore.nn import FlopCountAnalysis, parameter_count

if torch.cuda.is_available():
    torch.cuda.empty_cache()

warnings.filterwarnings("ignore")

torch.manual_seed(2222)
np.random.seed(2222)
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ========================== Hyperparameters ==========================
beta = 0.5
threshold = 1.0
FRAMES_NUMBER = 8
num_steps = FRAMES_NUMBER
spike_grad = surrogate.atan(alpha=2)

LOCAL_TRAIN_EPOCHS = 100
NUM_CLIENTS_LIST   = [3, 15]
DIRICHLET_ALPHA    = 0.5
BATCH_SIZE         = 16
VAL_RATIO          = 0.15          # 10 % of each client's data for validation

NUM_CLASSES        = 11
INPUT_CHANNELS     = 2
H, W               = 128, 128
SPATIAL_SIZE       = 128
VAL_RATIO = 0.1

# ========================== Augmentations ==========================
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
    bwd_macs  = 1 * fwd_macs
    total_macs = 2 * fwd_macs
    params = parameter_count(model)[""]
    return fwd_macs, bwd_macs, total_macs, params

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
    if x.dim() == 4:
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
                 bias=False, num_class=NUM_CLASSES, dropout=0.1, beta=0.55):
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

    def forward(self, x, return_reg=False):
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

        del spk_rec, mem_rec
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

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
            x = y.detach() if self.training else y
        return g_cls

    def local_update(self, train_loader, val_loader, local_epochs=1):
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        total_correct = total_samples = 0
        best_val_acc = -1.0
        best_state = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        for epoch in range(local_epochs):
            self.train()
            for x, labels in train_loader:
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
                    y, g, _ = cw(x, return_reg=True)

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

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                del x, labels
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            val_acc = evaluate(self, val_loader)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.cpu().clone() for k, v in self.state_dict().items()}

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if best_state is not None:
            self.load_state_dict(best_state)
            self.to(device)

        train_acc = 100.0 * total_correct / total_samples if total_samples > 0 else 0.0

        peak_mem_mb = 0.0
        if torch.cuda.is_available():
            peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

        return train_acc, best_val_acc, peak_mem_mb

def partition_data(dataset, num_clients, iid=True, alpha=0.5, seed=2222, num_classes=11):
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

def get_dvs_datasets(num_clients, iid=True, d_alpha=0.5, seed=2222,
                     root='./data/DVS128Gesture', frames_number=FRAMES_NUMBER):
    os.makedirs(root, exist_ok=True)

    train_set = DVS128Gesture(
        root=root, train=True, data_type='frame',
        frames_number=frames_number, split_by='number'
    )
    test_set = DVS128Gesture(
        root=root, train=False, data_type='frame',
        frames_number=frames_number, split_by='number'
    )

    print(f"DVS Gesture train size: {len(train_set)}   test size: {len(test_set)}")

    # train_aug = DVSAugment(p_time_jitter=0.5, p_channel_jitter=0.3, max_shift=2, channel_sigma=0.05)

    train_dataset = FixedLengthDVS(train_set, T=frames_number,
                                   spatial_size=SPATIAL_SIZE, augment=None)
    test_dataset  = FixedLengthDVS(test_set,  T=frames_number,
                                   spatial_size=SPATIAL_SIZE, augment=None)

    client_datasets = partition_data(
        train_dataset, num_clients, iid=iid,
        alpha=d_alpha, seed=seed, num_classes=NUM_CLASSES
    )
    client_sizes = [len(ds) for ds in client_datasets]
    return client_datasets, test_dataset, client_sizes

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


def run_local_only_experiment(num_clients, iid, d_alpha, local_epochs=LOCAL_TRAIN_EPOCHS):
    torch.manual_seed(2222)
    np.random.seed(2222)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2222)

    setting = "IID" if iid else "NonIID"
    postfix = f"LocalOnlyFOSNN_DVS_C{num_clients}_{setting}_a{d_alpha}"
    info_csv = f"info_{postfix}.csv"

    if os.path.exists(info_csv):
        os.remove(info_csv)

    with open(info_csv, 'w', newline='') as f:
        csv.writer(f).writerow([
            "client_id", "num_clients", "setting", "d_alpha",
            "train_acc", "best_val_acc", "test_acc", "peak_gpu_mem_MB", "train_time_s"
        ])

    print(f"\n{'='*70}")
    print(f"LOCAL-ONLY training | Clients={num_clients} | {setting} | α={d_alpha}")
    print(f"{'='*70}")

    client_datasets, test_dataset, client_sizes = get_dvs_datasets(
        num_clients, iid=iid, d_alpha=d_alpha, seed=2222,
        root='./data/DVS128Gesture', frames_number=FRAMES_NUMBER
    )

    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=0, pin_memory=True, drop_last=False)


    ref_model = TinySNN(
        in_channels=INPUT_CHANNELS, num_class=NUM_CLASSES, dropout=0.15,
        learning_rate=0.002, weight_decay=5e-4
    ).to(device)

    n_params = count_parameters(ref_model)
    fwd_macs, bwd_macs, total_macs, _ = count_flops_macs(ref_model, batch_size=1)
    print(f"Params                 : {n_params:,}")
    print(f"Forward MACs (B=1)     : {fwd_macs/1e9:.3f} G")
    print(f"Total training step    : {total_macs/1e9:.3f} G")

    del ref_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    client_test_accs = []
    client_train_accs = []
    client_val_accs = []
    client_peak_mems = []

    for cid in range(num_clients):
        print(f"\n--- Client {cid+1}/{num_clients} (size={client_sizes[cid]}) ---")
        t0 = time.time()

        client_ds = client_datasets[cid]
        n_val = max(1, int(len(client_ds) * VAL_RATIO))
        n_train = len(client_ds) - n_val
        generator = torch.Generator().manual_seed(2222 + cid)
        train_ds, val_ds = random_split(client_ds, [n_train, n_val], generator=generator)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                                  num_workers=0, pin_memory=True, drop_last=True)
        val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                                  num_workers=0, pin_memory=True, drop_last=False)

        model = TinySNN(
            in_channels=INPUT_CHANNELS, num_class=NUM_CLASSES, dropout=0.15,
            learning_rate=0.002, weight_decay=5e-4
        ).to(device)

        for opt in model.optimizers:
            for pg in opt.param_groups:
                pg['lr'] = 0.002

        train_acc, best_val_acc, peak_mem = model.local_update(
            train_loader, val_loader, local_epochs=local_epochs
        )

        test_acc = evaluate(model, test_loader)
        elapsed = time.time() - t0

        client_train_accs.append(train_acc)
        client_val_accs.append(best_val_acc)
        client_test_accs.append(test_acc)
        client_peak_mems.append(peak_mem)

        with open(info_csv, 'a', newline='') as f:
            csv.writer(f).writerow([
                cid, num_clients, setting, d_alpha,
                f"{train_acc:.4f}", f"{best_val_acc:.4f}", f"{test_acc:.4f}",
                f"{peak_mem:.1f}", f"{elapsed:.1f}"
            ])

        print(f"Client {cid:02d} | Train {train_acc:.2f}% | Best Val {best_val_acc:.2f}% | "
              f"Test {test_acc:.2f}% | Peak GPU {peak_mem:.1f} MB | Time {elapsed:.1f}s")

        del model, train_loader, val_loader
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        import gc
        gc.collect()

    mean_test_acc  = float(np.mean(client_test_accs))
    std_test_acc   = float(np.std(client_test_accs))
    mean_train_acc = float(np.mean(client_train_accs))
    mean_val_acc   = float(np.mean(client_val_accs))
    mean_peak_mem  = float(np.mean(client_peak_mems))
    max_peak_mem   = float(np.max(client_peak_mems))

    with open(info_csv, 'a', newline='') as f:
        csv.writer(f).writerow([])
        csv.writer(f).writerow([
            "MEAN", num_clients, setting, d_alpha,
            f"{mean_train_acc:.4f}", f"{mean_val_acc:.4f}", f"{mean_test_acc:.4f}",
            f"{mean_peak_mem:.1f}", ""
        ])
        csv.writer(f).writerow([
            "STD", num_clients, setting, d_alpha,
            "", "", f"{std_test_acc:.4f}", "", ""
        ])

    print(f"\n>>> Mean Test Acc (best-val models) = {mean_test_acc:.2f}% ± {std_test_acc:.2f}%")
    print(f">>> Mean Best Val Acc = {mean_val_acc:.2f}%")
    print(f">>> Mean Train Acc = {mean_train_acc:.2f}%")
    print(f">>> Peak GPU RAM (avg/max) = {mean_peak_mem:.1f}/{max_peak_mem:.1f} MB")
    print(f"Finished {postfix}")

    return mean_test_acc, std_test_acc


if __name__ == '__main__':
    client_list = [3, 15]
    settings = [True, False]          # IID / Non-IID
    dirichlet_list = [0.5]

    results_summary = []

    for n_clients in client_list:
        for iid_flag in settings:
            for alpha in dirichlet_list:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                mean_acc, std_acc = run_local_only_experiment(
                    num_clients=n_clients,
                    iid=iid_flag,
                    d_alpha=alpha,
                    local_epochs=LOCAL_TRAIN_EPOCHS
                )
                results_summary.append(
                    (n_clients, "IID" if iid_flag else "NonIID", alpha, mean_acc, std_acc)
                )

    print("\n" + "="*60)
    print("FINAL SUMMARY – Local-only training (no FL)")
    print("="*60)
    for n, s, a, mean, std in results_summary:
        print(f"Clients={n:2d} | {s:6s} | α={a} | Mean Test Acc = {mean:.2f}% ± {std:.2f}%")
    print("All local-only experiments completed successfully!")