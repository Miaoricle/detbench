"""Train torchvision Faster R-CNN (MobileNetV3-Large FPN) on the prepared split.

Starts from COCO-pretrained weights, swaps the box head for 4 damage classes.
Keeps the checkpoint with the best val mAP50-95 from the shared evaluator.

  python scripts/train_frcnn.py --epochs 24 --batch 4
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from frcnn_common import CocoDetDataset, build_model, collate, predict_coco  # noqa: E402

from detbench.evaluate import evaluate  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/rdd_india")
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--name", default="frcnn_mbv3")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, out = Path(a.data), Path("runs", a.name)
    (out / "weights").mkdir(parents=True, exist_ok=True)

    train_ds = CocoDetDataset(data / "coco/train.json", data / "images/train", train=True)
    loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=a.batch,
        shuffle=True,
        num_workers=a.workers,
        collate_fn=collate,
        persistent_workers=a.workers > 0,
    )
    model = build_model(num_classes=4, imgsz=a.imgsz, pretrained=True).to(dev)

    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.SGD(params, lr=a.lr * a.batch / 16, momentum=0.9, weight_decay=1e-4)
    steps = a.epochs * len(loader)
    warmup = min(500, len(loader))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + np.cos(np.pi * s / steps))
    )
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")

    best, log = -1.0, []
    t0 = time.time()
    for epoch in range(a.epochs):
        model.train()
        total, finite, skipped = 0.0, 0, 0
        for imgs, targets in loader:
            imgs = [i.to(dev) for i in imgs]
            targets = [{k: v.to(dev) for k, v in t.items() if torch.is_tensor(v)} for t in targets]
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                loss = sum(model(imgs, targets).values())
            sched.step()
            if not torch.isfinite(loss):
                # fp16 overflow: skip the batch instead of letting one NaN poison the epoch
                skipped += 1
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
            finite += 1

        dets = predict_coco(model, data / "coco/val.json", data / "images/val", dev)
        val = evaluate(data / "coco/val.json", dets)
        log.append(
            {
                "epoch": epoch + 1,
                "loss": total / max(finite, 1),
                "skipped_nonfinite": skipped,
                "val_map": val["map"],
                "val_map50": val["map50"],
            }
        )
        print(json.dumps(log[-1]), flush=True)
        if (val["map"] or 0) > best:
            best = val["map"] or 0
            torch.save(model.state_dict(), out / "weights/best.pt")

    hours = (time.time() - t0) / 3600
    (out / "train_meta.json").write_text(
        json.dumps(
            {
                "model": "fasterrcnn_mobilenet_v3_large_fpn",
                "epochs": a.epochs,
                "batch": a.batch,
                "imgsz": a.imgsz,
                "train_hours": round(hours, 2),
                "log": log,
            }
        )
    )
    print(f"done in {hours:.2f} h, best val mAP50-95 {best:.3f}")


if __name__ == "__main__":
    main()
