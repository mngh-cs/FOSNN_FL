import os
import time
import csv
import warnings
import random
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset, random_split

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

TOTAL_EPOCHS      = 150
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

    print(f"SHD train_x shape: {train_x.shape}   test_x shape: {test_x.shape}")

    train_dataset = TensorDataset(train_x, train_y)
    test_dataset  = TensorDataset(test_x,  test_y)

    client_datasets = partition_data(
        train_dataset, num_clients, iid=iid,
        alpha=d_alpha, seed=SEED, num_classes=NUM_CLASSES
    )

    client_train_loaders = []
    client_val_loaders = []
    client_sizes = []

    for cid, ds in enumerate(client_datasets):
        n = len(ds)
        n_val = max(1, int(VAL_RATIO * n))
        n_train = n - n_val

        generator = torch.Generator().manual_seed(SEED + cid)
        train_ds, val_ds = random_split(ds, [n_train, n_val], generator=generator)

        client_train_loaders.append(
            DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                       num_workers=0, pin_memory=True)
        )
        client_val_loaders.append(
            DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                       num_workers=0, pin_memory=True)
        )
        client_sizes.append(n) 

    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=True)
    return client_train_loaders, client_val_loaders, test_loader, client_sizes


def cosine_lr(epoch, total_epochs, base_lr=BASE_LR, min_lr=MIN_LR):
    if total_epochs <= 1:
        return base_lr
    progress = (epoch - 1) / (total_epochs - 1)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + np.cos(np.pi * progress))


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


def train_one_client(client_id, train_loader, val_loader, test_loader,
                     total_epochs, client_size):
    model = StandardSNN(num_classes=NUM_CLASSES, beta=beta).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    best_val_acc = 0.0
    best_state = None
    history = []

    for epoch in range(1, total_epochs + 1):
        model.train()
        current_lr = cosine_lr(epoch, total_epochs)
        for param_group in optimizer.param_groups:
            param_group['lr'] = current_lr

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
        val_acc   = evaluate(model, val_loader)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history.append((epoch, train_acc, val_acc, current_lr))

        if epoch % 20 == 0 or epoch == 1 or epoch == total_epochs:
            print(f"  Client {client_id:02d} | Epoch {epoch:03d}/{total_epochs} | "
                  f"Train {train_acc:.2f}% | Val {val_acc:.2f}% | "
                  f"BestVal {best_val_acc:.2f}% | LR {current_lr:.6f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    test_acc = evaluate(model, test_loader)

    peak_mem_mb = 0.0
    if torch.cuda.is_available():
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    return {
        "client_id": client_id,
        "client_size": client_size,
        "best_val_acc": best_val_acc,
        "test_acc": test_acc,          
        "peak_mem_mb": peak_mem_mb,
        "history": history,
        "model_state": best_state if best_state is not None else model.state_dict(),
    }


def run_local_experiment(num_clients: int, iid: bool, d_alpha: float,
                         total_epochs: int = TOTAL_EPOCHS):

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    setting = "IID" if iid else "NonIID"
    postfix = f"LocalOnlyBP_SHD_C{num_clients}_{setting}_a{d_alpha}"
    info_csv = f"info_{postfix}.csv"

    if os.path.exists(info_csv):
        os.remove(info_csv)

    with open(info_csv, "w", newline="") as f:
        csv.writer(f).writerow([
            "client_id", "num_clients", "setting", "client_size",
            "best_val_acc", "test_acc", "peak_gpu_mem_MB"
        ])

    print(f"\n{'='*70}")
    print(f"Pure Local Training | Clients={num_clients} | {setting} | SHD")
    print(f"Each client trains independently for {total_epochs} epochs")
    print(f"Validation split: {VAL_RATIO*100:.0f}% of each client's data")
    print(f"Model selection based on validation accuracy → final test accuracy")
    print(f"{'='*70}")

    client_train_loaders, client_val_loaders, test_loader, client_sizes = get_shd_dataloaders(
        num_clients, iid=iid, batch_size=BATCH_SIZE, d_alpha=d_alpha,
        n_time_bins=num_steps
    )

    print("\nClient partition sizes (before 90/10 split):")
    for i, size in enumerate(client_sizes):
        n_val = max(1, int(VAL_RATIO * size))
        n_train = size - n_val
        print(f"  Client {i:02d}: {size} samples → train={n_train}, val={n_val}")
    print(f"  Total   : {sum(client_sizes)} samples\n")

    dummy_model = StandardSNN(num_classes=NUM_CLASSES, beta=beta).to(device)
    n_params = count_parameters(dummy_model)
    fwd_macs, bwd_macs, total_macs, _ = count_flops_macs(dummy_model, batch_size=1)
    del dummy_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Params              : {n_params:,}")
    print(f"Forward MACs        : {fwd_macs/1e9:.3f} G")
    print(f"Backward MACs       : {bwd_macs/1e9:.3f} G")
    print(f"Total training step : {total_macs/1e9:.3f} G\n")

    all_results = []
    t0 = time.time()

    for cid in range(num_clients):
        print(f"\n----- Training Client {cid} ({client_sizes[cid]} samples) -----")
        result = train_one_client(
            client_id=cid,
            train_loader=client_train_loaders[cid],
            val_loader=client_val_loaders[cid],
            test_loader=test_loader,
            total_epochs=total_epochs,
            client_size=client_sizes[cid],
        )
        all_results.append(result)

        torch.save(result["model_state"],
                   f"LocalOnly_C{num_clients}_{setting}_client{cid}_best.pth")

        with open(info_csv, "a", newline="") as f:
            csv.writer(f).writerow([
                result["client_id"], num_clients, setting, result["client_size"],
                result["best_val_acc"], result["test_acc"], result["peak_mem_mb"]
            ])

    elapsed = time.time() - t0

    best_val_accs = [r["best_val_acc"] for r in all_results]
    test_accs     = [r["test_acc"] for r in all_results]
    avg_best_val  = float(np.mean(best_val_accs))
    avg_test      = float(np.mean(test_accs))
    std_test      = float(np.std(test_accs))

    print(f"\n{'='*70}")
    print(f"FINISHED | Clients={num_clients} | {setting}")
    print(f"{'='*70}")
    print(f"Average Best Val Acc   : {avg_best_val:.2f}%")
    print(f"Average Test Acc       : {avg_test:.2f}% ± {std_test:.2f}  (of best-val models)")
    print(f"Per-client test accs   : {[f'{a:.2f}%' for a in test_accs]}")
    print(f"Total wall time        : {elapsed/60:.1f} min")
    print(f"Results saved to       : {info_csv}")

    return avg_test, all_results


if __name__ == "__main__":
    client_list = [3, 15]
    dirichlet_list = [0.5]          
    settings = [True, False]       

    results_summary = []
    for n_clients in client_list:
        for iid_flag in settings:
            for alpha in dirichlet_list:
                avg_test, _ = run_local_experiment(
                    n_clients,
                    iid=iid_flag,
                    d_alpha=alpha,
                    total_epochs=TOTAL_EPOCHS
                )
                results_summary.append(
                    (n_clients, "IID" if iid_flag else "NonIID", alpha, avg_test)
                )

    print("\n" + "=" * 60)
    print("FINAL SUMMARY (Pure Local Training – SHD)")
    print("=" * 60)
    for n, s, a, acc in results_summary:
        print(f"Clients={n:2d} | {s:6s} | d_alpha={a} | Avg Test Acc (best-val) = {acc:.2f}%")
    print("All local experiments completed successfully!")