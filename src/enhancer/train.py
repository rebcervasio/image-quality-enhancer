"""Fine-tune the RRDBNet generator on blur-heavy synthetic degradations.

Generator-only training (no GAN): L1 + VGG perceptual loss, AMP on CUDA,
cosine LR schedule, periodic checkpointing, TensorBoard logging.

Typical Colab run:
    python -m enhancer.train --data-dir data/DIV2K_train_HR \
        --pretrained weights/RealESRGAN_x4plus.pth \
        --iters 30000 --batch-size 8 --lr 2e-5

Local CPU sanity check (no DIV2K, no VGG download):
    python -m enhancer.train --smoke-test
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .archs.rrdbnet import RRDBNet, download_stock_weights, load_rrdbnet
from .dataset import DegradedSRDataset, make_smoke_dataset
from .losses import CombinedLoss


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=str, default="data/DIV2K_train_HR",
                   help="Folder of HR training images")
    p.add_argument("--pretrained", type=str, default=None,
                   help="Checkpoint to fine-tune from ('stock' downloads RealESRGAN_x4plus)")
    p.add_argument("--iters", type=int, default=30000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--gt-size", type=int, default=128, help="HR crop size (LR = /4)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--l1-weight", type=float, default=1.0)
    p.add_argument("--perceptual-weight", type=float, default=1.0)
    p.add_argument("--no-perceptual", action="store_true",
                   help="L1 only (skips the VGG19 weights download)")
    p.add_argument("--save-dir", type=str, default="runs/finetune")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--ckpt-every", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke-test", action="store_true",
                   help="2 CPU iterations on tiny synthetic data to catch bugs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    if args.smoke_test:
        args.iters = 2
        args.batch_size = 2
        args.gt_size = 64
        args.num_workers = 0
        args.no_perceptual = True
        args.log_every = 1
        args.ckpt_every = 2
        if not Path(args.data_dir).is_dir():
            args.data_dir = str(make_smoke_dataset(Path(args.save_dir) / "smoke_data"))
        print("[smoke-test] 2 iterations, gt_size=64, L1 only, data:", args.data_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    print(f"Device: {device}  AMP: {use_amp}")

    dataset = DegradedSRDataset(args.data_dir, gt_size=args.gt_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=use_amp,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    print(f"Dataset: {len(dataset)} HR images from {args.data_dir}")

    if args.pretrained == "stock":
        args.pretrained = download_stock_weights("weights/RealESRGAN_x4plus.pth")
    if args.pretrained:
        model = load_rrdbnet(args.pretrained, device=device)
        print(f"Loaded pretrained weights: {args.pretrained}")
    else:
        model = RRDBNet().to(device)
        print("Training from random init (fine-tuning from stock is recommended)")
    model.train()

    criterion = CombinedLoss(
        l1_weight=args.l1_weight,
        perceptual_weight=args.perceptual_weight,
        use_perceptual=not args.no_perceptual,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.99))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.iters, eta_min=args.lr * 0.05
    )
    scaler = torch.amp.GradScaler(enabled=use_amp)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(save_dir / "tb"))
    except ImportError:
        writer = None
        print("tensorboard not installed; skipping logging")

    def save_ckpt(step: int, name: str | None = None) -> None:
        path = save_dir / (name or f"ckpt_{step:06d}.pth")
        torch.save({"params_ema": model.state_dict(), "step": step}, path)
        print(f"[{step}] saved {path}")

    step = 0
    t0 = time.time()
    data_iter = iter(loader)
    while step < args.iters:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        lr_img = batch["lr"].to(device, non_blocking=True)
        hr_img = batch["hr"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, enabled=use_amp):
            pred = model(lr_img)
            loss, logs = criterion(pred, hr_img)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        step += 1

        if step % args.log_every == 0:
            ips = step / (time.time() - t0)
            msg = "  ".join(f"{k}={v:.4f}" for k, v in logs.items())
            print(f"[{step}/{args.iters}] {msg}  lr={scheduler.get_last_lr()[0]:.2e}  {ips:.2f} it/s")
            if writer:
                for k, v in logs.items():
                    writer.add_scalar(k, v, step)
                writer.add_scalar("lr", scheduler.get_last_lr()[0], step)

        if step % args.ckpt_every == 0:
            save_ckpt(step)

    save_ckpt(step, "final.pth")
    if writer:
        writer.close()
    print(f"Done: {step} iterations in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
