"""Export the trained YOLO11n to deployment runtimes and measure what each one costs and buys.

For every variant: export (if needed), predict on the test split with the same
settings as benchmark.py, score with the shared evaluator, then time batch-1
inference end to end (preprocess + model + NMS) from an already decoded image.

Each variant runs in its own process so one runtime's memory does not leak into
the next one's timings. Finished variants are skipped, so the script can be
re-run after an interruption.

  python scripts/deploy_bench.py                 # all variants, then the table
  python scripts/deploy_bench.py --only trt_fp16 # one variant
  python scripts/deploy_bench.py --table         # print the table only
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from detbench.report import deploy_table

# key: (label, device, export format or None for plain PyTorch, export kwargs, predict kwargs)
VARIANTS = {
    "pt_fp32_gpu": ("PyTorch FP32", "gpu", None, {}, {}),
    "pt_fp16_gpu": ("PyTorch FP16", "gpu", None, {}, {"half": True}),
    "onnx_gpu": ("ONNX Runtime FP32", "gpu", "onnx", {}, {}),
    "trt_fp16": ("TensorRT FP16", "gpu", "engine", {"half": True}, {}),
    "trt_int8": ("TensorRT INT8", "gpu", "engine", {"int8": True}, {}),
    "pt_fp32_cpu": ("PyTorch FP32", "cpu", None, {}, {}),
    "onnx_cpu": ("ONNX Runtime FP32", "cpu", "onnx", {}, {}),
    "ov_fp32": ("OpenVINO FP32", "cpu", "openvino", {}, {}),
    "ov_int8": ("OpenVINO INT8", "cpu", "openvino", {"int8": True}, {}),
}


def size_mb(path: Path) -> float:
    files = [path] if path.is_file() else [f for f in path.rglob("*") if f.is_file()]
    return round(sum(f.stat().st_size for f in files) / 1e6, 2)


def export(a, fmt, kwargs) -> Path:
    """Export from a copy of best.pt named after the precision so outputs don't overwrite each other."""
    from ultralytics import YOLO

    tag = "int8" if kwargs.get("int8") else "fp16" if kwargs.get("half") else "fp32"
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "exports.json"
    done = json.loads(manifest.read_text()) if manifest.exists() else {}
    key = f"{fmt}_{tag}"
    if key in done and Path(done[key]).exists():
        return Path(done[key])
    src = out / f"{a.model}_{tag}.pt"
    shutil.copy(a.weights, src)
    extra = {"data": str(Path(a.data, "data.yaml"))} if kwargs.get("int8") else {}
    device = 0 if fmt == "engine" else "cpu"
    path = YOLO(src).export(format=fmt, imgsz=a.imgsz, device=device, batch=1, **kwargs, **extra)
    done[key] = str(path)
    manifest.write_text(json.dumps(done, indent=1))
    return Path(path)


def run_one(a, key):
    import torch
    from PIL import Image
    from ultralytics import YOLO

    from detbench.evaluate import evaluate
    from detbench.latency import measure

    label, dev, fmt, exp_kw, pred_kw = VARIANTS[key]
    path = Path(a.weights) if fmt is None else export(a, fmt, exp_kw)
    device = 0 if dev == "gpu" else "cpu"
    model = YOLO(str(path), task="detect")
    kw = {"imgsz": a.imgsz, "device": device, "verbose": False, "max_det": 100, **pred_kw}

    data = Path(a.data)
    gt_file = data / f"coco/{a.split}.json"
    img_dir = data / f"images/{a.split}"
    gt = json.loads(gt_file.read_text())
    dets = []
    for info in gt["images"]:
        r = model.predict(str(img_dir / info["file_name"]), conf=0.001, **kw)[0]
        for (x1, y1, x2, y2), s, c in zip(
            r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist(), strict=True
        ):
            dets.append(
                {
                    "image_id": info["id"],
                    "category_id": int(c) + 1,
                    "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                    "score": round(s, 5),
                }
            )
    if fmt == "onnx" and dev == "gpu":
        # onnxruntime-gpu quietly falls back to the CPU when its CUDA libraries are missing
        providers = model.predictor.model.backend.session.get_providers()
        if "CUDAExecutionProvider" not in providers:
            raise SystemExit(f"ONNX Runtime is not using CUDA (providers: {providers})")
    metrics = evaluate(gt_file, dets)

    sample = Image.open(img_dir / gt["images"][0]["file_name"]).convert("RGB")
    gpu = dev == "gpu"
    latency = measure(
        lambda: model.predict(sample, conf=0.25, **kw),
        warmup=20 if gpu else 5,
        runs=a.gpu_runs if gpu else a.cpu_runs,
        sync=torch.cuda.synchronize if gpu else None,
    )
    result = {
        "key": key,
        "variant": label,
        "device": dev,
        "file": str(path),
        "size_mb": size_mb(path),
        "map": metrics["map"],
        "map50": metrics["map50"],
        "per_class": metrics["per_class"],
        "p50_ms": latency["p50_ms"],
        "latency": latency,
        "versions": {"torch": torch.__version__, **runtime_versions()},
    }
    res = Path(a.results) / f"{a.model}_{key}.json"
    res.parent.mkdir(parents=True, exist_ok=True)
    res.write_text(json.dumps(result, indent=1))
    print(f"{label} ({dev}): mAP50-95 {result['map']:.3f}  p50 {result['p50_ms']:.1f} ms  {result['size_mb']} MB")


def runtime_versions():
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for pkg in ("ultralytics", "onnxruntime-gpu", "tensorrt-cu12", "openvino"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def load_rows(a):
    rows = []
    for key in VARIANTS:
        f = Path(a.results) / f"{a.model}_{key}.json"
        if f.exists():
            rows.append(json.loads(f.read_text()))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolo11n")
    p.add_argument("--weights", default="runs/yolo11n/weights/best.pt")
    p.add_argument("--data", default="data/rdd_india")
    p.add_argument("--split", default="test")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--out-dir", default="runs/deploy")
    p.add_argument("--results", default="results/deploy")
    p.add_argument("--gpu-runs", type=int, default=300)
    p.add_argument("--cpu-runs", type=int, default=50)
    p.add_argument("--only", choices=list(VARIANTS))
    p.add_argument("--table", action="store_true")
    a = p.parse_args()

    if a.only:
        run_one(a, a.only)
        return
    if not a.table:
        for key in VARIANTS:
            if (Path(a.results) / f"{a.model}_{key}.json").exists():
                print(f"skip {key} (done)")
                continue
            print(f"run {key}", flush=True)
            args = [sys.executable, __file__, "--only", key, *sys.argv[1:]]
            if subprocess.call(args) != 0:
                print(f"FAILED {key}", flush=True)
    print(deploy_table(load_rows(a)))


if __name__ == "__main__":
    main()
