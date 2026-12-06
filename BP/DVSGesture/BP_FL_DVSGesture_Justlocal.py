import os
import time
import copy
import csv
import warnings
import random
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

import snntorch as snn
from snntorch import surrogate

from spikingjelly.datasets.dvs128_gesture import DVS128Gesture

from fvcore.nn import FlopCountAnalysis, parameter_count

import gc

warnings.filterwarnings("ignore")

SEED = 2222
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

BETA          = 0.5
threshold     = 1.0
FRAMES_NUMBER = 8
spike_grad    = surrogate.atan(alpha=2.0)

NUM_ROUNDS         = 100
LOCAL_EPOCHS       = 1
TOTAL_LOCAL_EPOCHS = NUM_ROUNDS * LOCAL_EPOCHS

DIRICHLET_ALPHA    = 0.1
NUM_CLASSES        = 11
INPUT_CHANNELS     = 2
BATCH_SIZE         = 16
BASE_LR            = 0.002
MIN_LR             = 1e-4
WEIGHT_DECAY       = 5e-4
SPATIAL_SIZE       = 128
VAL_RATIO          = 0.15

root = "./data/DVS128Gesture"

class FixedLengthDVS(Dataset):
    def __init__(self, base_dataset, T=FRAMES_NUMBER, spatial_size=SPATIAL_SIZE):
        self.base = base_dataset
        self.T = T
        self.spatial_size = spatial_size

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
            if factor > 1:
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
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, beta=BETA):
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
    def __init__(self, num_classes=NUM_CLASSES, beta=BETA):
        super().__init__()
        self.block1 = SpikingConvBlock(INPUT_CHANNELS, 100, 3, 2, 1, beta)
        self.block2 = SpikingConvBlock(100, 200, 3, 1, 1, beta)
        self.block3 = SpikingConvBlock(200, 400, 3, 2, 1, beta)
        self.block4 = SpikingConvBlock(400, 400, 3, 1, 1, beta)
        self.classifier = nn.Linear(400, num_classes)

    def _spatial_pool(self, x, kernel_size=2, stride=2):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        out_h = max(1, H // stride)
        out_w = max(1, W // stride)
        x = F.adaptive_avg_pool2d(x, (out_h, out_w))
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


def split_train_val(subset: Subset, val_ratio: float = VAL_RATIO, seed: int = SEED):
    n = len(subset)
    n_val = max(1, int(round(n * val_ratio)))
    n_train = n - n_val

    g = torch.Generator().manual_seed(seed)
    indices = torch.randperm(n, generator=g).tolist()

    train_idx = indices[:n_train]
    val_idx   = indices[n_train:]

    return Subset(subset, train_idx), Subset(subset, val_idx)


def get_dvs_dataloaders(num_clients, iid=True, batch_size=BATCH_SIZE, d_alpha=0.5,
                        root=root, frames_number=FRAMES_NUMBER):
    os.makedirs(root, exist_ok=True)

    train_set = DVS128Gesture(
        root=root, train=True, data_type="frame",
        frames_number=frames_number, split_by="number"
    )
    test_set = DVS128Gesture(
        root=root, train=False, data_type="frame",
        frames_number=frames_number, split_by="number"
    )

    print(f"DVS Gesture train size: {len(train_set)}   test size: {len(test_set)}")

    train_dataset = FixedLengthDVS(train_set, T=frames_number, spatial_size=SPATIAL_SIZE)
    test_dataset  = FixedLengthDVS(test_set,  T=frames_number, spatial_size=SPATIAL_SIZE)

    client_datasets = partition_data(
        train_dataset, num_clients, iid=iid,
        alpha=d_alpha, seed=SEED, num_classes=NUM_CLASSES
    )

    client_train_loaders = []
    client_val_loaders   = []
    client_sizes         = [] 

    for cid, client_ds in enumerate(client_datasets):
        train_subset, val_subset = split_train_val(client_ds, val_ratio=VAL_RATIO, seed=SEED + cid)

        train_loader = DataLoader(
            train_subset, batch_size=batch_size, shuffle=True,
            num_workers=0, pin_memory=True, drop_last=True
        )
        val_loader = DataLoader(
            val_subset, batch_size=batch_size, shuffle=False,
            num_workers=0, pin_memory=True, drop_last=False
        )

        client_train_loaders.append(train_loader)
        client_val_loaders.append(val_loader)
        client_sizes.append(len(client_ds))

        print(f"  Client {cid:02d}: total={len(client_ds)}, "
              f"train={len(train_subset)}, val={len(val_subset)}")

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=True, drop_last=False
    )

    return client_train_loaders, client_val_loaders, test_loader, client_sizes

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


def cosine_lr(epoch_idx, total_epochs, base_lr=BASE_LR, min_lr=MIN_LR):
    if total_epochs <= 1:
        return base_lr
    progress = (epoch_idx - 1) / (total_epochs - 1)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + np.cos(np.pi * progress))


def train_one_client(model, train_loader, val_loader, test_loader,
                     total_epochs, client_id):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    best_val_acc = 0.0
    best_state   = None
    final_train_acc = 0.0

    for epoch in range(1, total_epochs + 1):
        current_lr = cosine_lr(epoch, total_epochs)
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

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
        final_train_acc = train_acc

        val_acc = evaluate(model, val_loader)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

        if epoch % 20 == 0 or epoch == total_epochs:
            print(f"  Client {client_id:02d} | Epoch {epoch:03d}/{total_epochs} | "
                  f"Train {train_acc:.2f}% | Val {val_acc:.2f}% | "
                  f"BestVal {best_val_acc:.2f}% | LR {current_lr:.6f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    final_test_acc = evaluate(model, test_loader)

    peak_mem_mb = 0.0
    if torch.cuda.is_available():
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    return final_test_acc, best_val_acc, peak_mem_mb, final_train_acc


def run_local_experiment(num_clients: int, iid: bool, d_alpha: float,
                         total_epochs: int = TOTAL_LOCAL_EPOCHS):

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    setting = "IID" if iid else "NonIID"
    postfix = f"LocalOnly_DVS_C{num_clients}_{setting}_a{d_alpha}"
    info_csv = f"info_{postfix}.csv"

    if os.path.exists(info_csv):
        os.remove(info_csv)

    with open(info_csv, "w", newline="") as f:
        csv.writer(f).writerow([
            "client_id", "num_clients", "setting", "d_alpha",
            "final_test_acc", "best_val_acc", "final_train_acc",
            "peak_gpu_mem_MB", "client_size",
            "params", "fwd_macs_G", "bwd_macs_G", "total_macs_G"
        ])

    print(f"\n{'='*70}")
    print(f"Independent Local Training | Clients={num_clients} | {setting} | α={d_alpha}")
    print(f"Each client trains for {total_epochs} epochs on its own data only")
    print(f"10% of local data held out as validation; model selection on Val Acc")
    print(f"{'='*70}")

    client_train_loaders, client_val_loaders, test_loader, client_sizes = get_dvs_dataloaders(
        num_clients, iid=iid, batch_size=BATCH_SIZE, d_alpha=d_alpha,
        root=root, frames_number=FRAMES_NUMBER
    )

    print(f"Client sizes (before split): {client_sizes}")
    print(f"Total samples: {sum(client_sizes)}")

    dummy_model = StandardSNN(num_classes=NUM_CLASSES, beta=BETA).to(device)
    n_params = count_parameters(dummy_model)
    fwd_macs, bwd_macs, total_macs, _ = count_flops_macs(dummy_model, batch_size=1)
    print(f"Params          : {n_params:,}")
    print(f"Forward MACs    : {fwd_macs/1e9:.3f} G")
    print(f"Backward MACs   : {bwd_macs/1e9:.3f} G")
    print(f"Total train step: {total_macs/1e9:.3f} G")
    del dummy_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    results = []

    for cid in range(num_clients):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.reset_accumulated_memory_stats(device)

        print(f"\n----- Training Client {cid} (size={client_sizes[cid]}) -----")
        t0 = time.time()

        client_model = StandardSNN(num_classes=NUM_CLASSES, beta=BETA).to(device)

        final_test, best_val, peak_mem, final_train = train_one_client(
            client_model,
            client_train_loaders[cid],
            client_val_loaders[cid],
            test_loader,
            total_epochs=total_epochs,
            client_id=cid
        )

        elapsed = time.time() - t0
        print(f"Client {cid} finished in {elapsed:.1f}s | "
              f"Final Test (best-Val model) {final_test:.2f}% | "
              f"Best Val {best_val:.2f}% | Peak GPU {peak_mem:.1f} MB")

        with open(info_csv, "a", newline="") as f:
            csv.writer(f).writerow([
                cid, num_clients, setting, d_alpha,
                final_test, best_val, final_train,
                peak_mem, client_sizes[cid],
                n_params, fwd_macs/1e9, bwd_macs/1e9, total_macs/1e9
            ])

        results.append({
            "client_id": cid,
            "final_test_acc": final_test,
            "best_val_acc": best_val,
            "peak_mem": peak_mem,
            "size": client_sizes[cid]
        })

        torch.save(client_model.state_dict(),
                   f"LocalOnly_C{num_clients}_{setting}_client{cid}_best.pth")

        del client_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.reset_accumulated_memory_stats(device)

    # Summary
    final_accs = [r["final_test_acc"] for r in results]
    best_vals  = [r["best_val_acc"]  for r in results]
    print(f"\n{'='*70}")
    print(f"SUMMARY – Independent Local Training | {num_clients} clients | {setting} α={d_alpha}")
    print(f"{'='*70}")
    for r in results:
        print(f"Client {r['client_id']:02d} | size={r['size']:4d} | "
              f"Final Test {r['final_test_acc']:.2f}% | Best Val {r['best_val_acc']:.2f}% | "
              f"Peak Mem {r['peak_mem']:.1f} MB")
    print(f"\nAverage Final Test Acc (best-Val models): {np.mean(final_accs):.2f}% ± {np.std(final_accs):.2f}")
    print(f"Average Best Val Acc                     : {np.mean(best_vals):.2f}% ± {np.std(best_vals):.2f}")
    print(f"Max Final Test Acc                       : {np.max(final_accs):.2f}%")
    print(f"Results saved to {info_csv}")
    print("All independent local experiments completed successfully!")

    return results

if __name__ == "__main__":
    client_list    = [3, 15]
    dirichlet_list = [0.5]
    settings       = [True, False]          # False = Non-IID, True = IID

    all_summaries = []
    for n_clients in client_list:
        for iid_flag in settings:
            for alpha in dirichlet_list:
                res = run_local_experiment(
                    n_clients,
                    iid=iid_flag,
                    d_alpha=alpha,
                    total_epochs=TOTAL_LOCAL_EPOCHS
                )
                avg_test = np.mean([r["final_test_acc"] for r in res])
                all_summaries.append((n_clients, "IID" if iid_flag else "NonIID", alpha, avg_test))

    print("\n" + "=" * 60)
    print("FINAL SUMMARY (Independent Local Training – DVSGesture)")
    print("=" * 60)
    for n, s, a, acc in all_summaries:
        print(f"Clients={n:2d} | {s:6s} | d_alpha={a} | Avg Final Test Acc = {acc:.2f}%")
    print("Done.")