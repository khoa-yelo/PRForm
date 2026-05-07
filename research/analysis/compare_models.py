"""Compare param count and runtime between PRForm (model.py) and PRFormNeXt (model_v2.py).

For each receptive-field variant (10k, 2k, 400nt, 80nt) and each `in_channels`,
build both models with the same hyperparameters, count trainable parameters,
and time forward / forward+backward passes on the available device.

Run:
    python compare_models.py                # default 4 in_channels, batch 4
    python compare_models.py --in-channels 4 6 8 --batch 4 --warmup 3 --iters 10
"""

from __future__ import annotations

import argparse
import time
from contextlib import contextmanager

import torch

import model as m1
import model_v2 as m2

VARIANTS = [
    # (name, flank, model_v1_class, model_v2_class)
    ("10k",   5000, m1.PRForm_10k,   m2.PRFormNeXt_10k),
    ("2k",    1000, m1.PRForm_2k,    m2.PRFormNeXt_2k),
    ("400nt", 200,  m1.PRForm_400nt, m2.PRFormNeXt_400nt),
    ("80nt",  40,   m1.PRForm_80nt,  m2.PRFormNeXt_80nt),
]


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@contextmanager
def cuda_sync(device: torch.device):
    yield
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_forward(model, x, iters, device):
    model.eval()
    with torch.no_grad():
        with cuda_sync(device):
            t0 = time.perf_counter()
            for _ in range(iters):
                model(x)
        with cuda_sync(device):
            t1 = time.perf_counter()
    return (t1 - t0) / iters


def time_fwd_bwd(model, x, iters, device):
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    with cuda_sync(device):
        t0 = time.perf_counter()
        for _ in range(iters):
            opt.zero_grad(set_to_none=True)
            y = model(x)
            loss = y.float().pow(2).mean()
            loss.backward()
    with cuda_sync(device):
        t1 = time.perf_counter()
    return (t1 - t0) / iters


def benchmark_one(ModelClass, in_channels, mid_channels, out_channels, dropout,
                  flank, batch, block_len, warmup, iters, device):
    model = ModelClass(
        in_channels=in_channels, mid_channels=mid_channels,
        out_channels=out_channels, dropout=dropout,
    ).to(device)
    n_params = count_params(model)
    x = torch.randn(batch, in_channels, block_len + 2 * flank, device=device)

    # warmup (counts toward both fwd and fwd+bwd JIT/cudnn autotune cost)
    for _ in range(warmup):
        with torch.no_grad():
            model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    t_fwd = time_forward(model, x, iters, device)
    t_fb = time_fwd_bwd(model, x, iters, device)

    del model, x
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return n_params, t_fwd, t_fb


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-channels", type=int, nargs="+", default=[4])
    ap.add_argument("--mid-channels", type=int, default=32)
    ap.add_argument("--out-channels", type=int, default=1,
                    help="v1 only supports 1; v2 will use the same value.")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--block-len", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    print(f"device: {device}")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"GPU:    {torch.cuda.get_device_name(device)}")
    print(
        f"settings: block_len={args.block_len}, batch={args.batch}, "
        f"mid={args.mid_channels}, out={args.out_channels}, "
        f"dropout={args.dropout}, warmup={args.warmup}, iters={args.iters}"
    )
    print()

    header = (
        f"{'variant':>6} {'in_ch':>5} {'model':>11} "
        f"{'params':>12} {'fwd ms':>10} {'fwd+bwd ms':>12} "
        f"{'fwd Δ×':>8} {'bwd Δ×':>8} {'param Δ×':>9}"
    )
    print(header)
    print("-" * len(header))

    for in_ch in args.in_channels:
        for name, flank, V1, V2 in VARIANTS:
            try:
                p1, fwd1, fb1 = benchmark_one(
                    V1, in_ch, args.mid_channels, args.out_channels, args.dropout,
                    flank, args.batch, args.block_len, args.warmup, args.iters, device,
                )
            except RuntimeError as e:
                print(f"{name:>6} {in_ch:>5}  v1 FAILED: {e}")
                continue
            try:
                p2, fwd2, fb2 = benchmark_one(
                    V2, in_ch, args.mid_channels, args.out_channels, args.dropout,
                    flank, args.batch, args.block_len, args.warmup, args.iters, device,
                )
            except RuntimeError as e:
                print(f"{name:>6} {in_ch:>5}  v2 FAILED: {e}")
                continue

            print(
                f"{name:>6} {in_ch:>5} {'PRForm (v1)':>11} "
                f"{p1:>12,} {fwd1*1e3:>10.2f} {fb1*1e3:>12.2f} "
                f"{'1.00':>8} {'1.00':>8} {'1.00':>9}"
            )
            print(
                f"{name:>6} {in_ch:>5} {'NeXt (v2)':>11} "
                f"{p2:>12,} {fwd2*1e3:>10.2f} {fb2*1e3:>12.2f} "
                f"{fwd2/fwd1:>8.2f} {fb2/fb1:>8.2f} {p2/p1:>9.2f}"
            )
            print()


if __name__ == "__main__":
    main()
