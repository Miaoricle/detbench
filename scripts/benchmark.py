"""Score one trained model on the test split and write results/<name>.json.

Same steps for every model:
  1. predict on the test split (conf 0.001, max 100 boxes) -> COCO detections
  2. detbench.evaluate  (one evaluator for everyone)
  3. detbench.errors    (error breakdown at score 0.25)
  4. latency, batch 1, end to end (preprocess + model + NMS), GPU and CPU

  python scripts/benchmark.py --kind ultralytics --weights runs/yolo11n/weights/best.pt --name YOLO11n
  python scripts/benchmark.py --kind frcnn --weights runs/frcnn_mbv3/weights/best.pt --name "Faster R-CNN MBv3"
"""

import argparse
import json
import platform
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from detbench.errors import analyse  # noqa: E402
from detbench.evaluate import evaluate  # noqa: E402
from detbench.latency import measure  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--kind", choices=["ultralytics", "frcnn"], required=True)
p.add_argument("--weights", required=True)
p.add_argument("--name", required=True)
p.add_argument("--data", default="data/rdd_india")
p.add_argument("--split", default="test")
p.add_argument("--imgsz", type=int, default=640)
p.add_argument("--cpu-runs", type=int, default=30)
p.add_argument("--gpu-runs", type=int, default=200)
a = p.parse_args()

data = Path(a.data)
gt_file = data / f"coco/{a.split}.json"
img_dir = data / f"images/{a.split}"
gt = json.loads(gt_file.read_text())
sample = Image.open(img_dir / gt["images"][0]["file_name"]).convert("RGB")


def ultralytics_runner(device):
    from ultralytics import RTDETR, YOLO

    m = (RTDETR if "rtdetr" in str(a.weights).lower() or "rt-detr" in a.name.lower() else YOLO)(a.weights)
    kw = {"imgsz": a.imgsz, "device": device, "verbose": False}
    return m, lambda img, conf=0.25: m.predict(img, conf=conf, max_det=100, **kw)


if a.kind == "ultralytics":
    model, run = ultralytics_runner(0 if torch.cuda.is_available() else "cpu")
    params_m = round(sum(q.numel() for q in model.model.parameters()) / 1e6, 2)
    ids = {i["file_name"]: i["id"] for i in gt["images"]}
    dets = []
    for info in gt["images"]:
        r = run(str(img_dir / info["file_name"]), conf=0.001)[0]
        for (x1, y1, x2, y2), s, c in zip(
            r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist(), strict=True
        ):
            dets.append(
                {
                    "image_id": ids[info["file_name"]],
                    "category_id": int(c) + 1,
                    "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                    "score": round(s, 5),
                }
            )

    def timed(device):
        _, r = ultralytics_runner(device)
        return lambda: r(sample)
else:
    from frcnn_common import build_model, count_params_m, predict_coco
    from torchvision.transforms.v2 import functional as F

    def load(dev):
        m = build_model(imgsz=a.imgsz, pretrained=False)
        m.load_state_dict(torch.load(a.weights, map_location=dev))
        return m.to(dev).eval()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load(dev)
    params_m = count_params_m(model)
    dets = predict_coco(model, gt_file, img_dir, dev)

    def timed(device):
        d = torch.device("cuda" if device == 0 else "cpu")
        m = load(d)
        m.roi_heads.score_thresh = 0.25

        @torch.no_grad()
        def f():
            x = F.to_dtype(F.to_image(sample), torch.float32, scale=True).to(d)
            return m([x])

        return f


Path("runs/preds").mkdir(parents=True, exist_ok=True)
Path(f"runs/preds/{a.name.replace(' ', '_')}_{a.split}.json").write_text(json.dumps(dets))

latency = {}
if torch.cuda.is_available():
    latency["gpu"] = measure(timed(0), warmup=20, runs=a.gpu_runs, sync=torch.cuda.synchronize)
latency["cpu"] = measure(timed("cpu"), warmup=3, runs=a.cpu_runs)

meta_file = Path(a.weights).parent.parent / "train_meta.json"
result = {
    "model": a.name,
    "weights": str(a.weights),
    "params_m": params_m,
    "split": a.split,
    "imgsz": a.imgsz,
    "train": json.loads(meta_file.read_text()) if meta_file.exists() else None,
    "metrics": evaluate(gt_file, dets),
    "errors": analyse(gt, dets, score_thr=0.25),
    "latency": latency,
    "hardware": {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu": platform.processor(),
        "torch": torch.__version__,
    },
}
if result["train"]:
    result["train"].pop("log", None)
Path("results").mkdir(exist_ok=True)
out = Path("results", a.name.lower().replace(" ", "_").replace("-", "_") + ".json")
out.write_text(json.dumps(result, indent=1))
m = result["metrics"]
print(
    f"{a.name}: mAP50-95 {m['map']:.3f}  mAP50 {m['map50']:.3f}  "
    f"GPU p50 {latency.get('gpu', {}).get('p50_ms', float('nan')):.1f} ms  CPU p50 {latency['cpu']['p50_ms']:.1f} ms"
)
print(f"-> {out}")
