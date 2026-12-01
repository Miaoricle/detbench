# detbench

Four object detectors trained on the same road-damage data and scored by the
same evaluator, on one 4 GB laptop GPU. The question: which detector is worth
using on this data and hardware, and where do they all fail?

Dataset: the India subset of [RDD2022](DATA_LICENSE.md), four damage classes
(D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole).

## Results

Test split, 1,165 images (688 of them have no damage). Latency is the median of
batch-1 inference at 640 px on an RTX 3050 Laptop GPU (200 runs) and an Intel
Core i7-12650H CPU (30 runs), after warm-up. It is timed from an already decoded
image to final boxes at score 0.25, so it includes resizing and NMS but not JPEG
decoding.

| Model | Params (M) | mAP50-95 | mAP50 | GPU p50 (ms) | CPU p50 (ms) |
|---|---:|---:|---:|---:|---:|
| RT-DETR-L | 32.8 | **0.145** | 0.352 | 62.5 | 645.6 |
| YOLO11n | 2.6 | 0.138 | **0.354** | **12.8** | **74.2** |
| YOLO11s | 9.4 | 0.123 | 0.338 | 16.5 | 154.3 |
| Faster R-CNN MobileNetV3-FPN | 18.9 | 0.101 | 0.283 | 24.6 | 113.3 |

![mAP50-95 against GPU latency](docs/speed_accuracy.png)

AP50 per class:

| Model | D00 | D10 | D20 | D40 |
|---|---:|---:|---:|---:|
| RT-DETR-L | 0.313 | 0.054 | 0.567 | 0.474 |
| YOLO11n | 0.337 | 0.027 | 0.587 | 0.466 |
| YOLO11s | 0.281 | 0.029 | 0.585 | 0.455 |
| Faster R-CNN MobileNetV3-FPN | 0.242 | 0.002 | 0.564 | 0.323 |

Where the detections go, at score ≥ 0.25 and IoU 0.5 (all classes summed;
1,079 ground-truth boxes):

| Model | Correct | Duplicate | Wrong class | Poor box | Background | Missed |
|---|---:|---:|---:|---:|---:|---:|
| RT-DETR-L | 666 | 209 | 53 | 516 | 692 | 413 |
| YOLO11n | 411 | 4 | 12 | 128 | 105 | 668 |
| YOLO11s | 366 | 4 | 5 | 121 | 71 | 713 |
| Faster R-CNN MobileNetV3-FPN | 474 | 7 | 26 | 253 | 250 | 605 |

"Poor box" means right class but IoU between 0.1 and 0.5; "background" means
the prediction overlaps no ground truth at all.

## What I take from it

- **YOLO11n is the practical pick.** It is within 0.007 mAP50-95 of RT-DETR-L,
  ties it on mAP50, and is about 5x faster on the GPU and 9x faster on the CPU
  with a twelfth of the parameters.
- **RT-DETR-L finds more damage but also invents more.** At the same 0.25
  threshold it gets the most correct boxes and the fewest misses, but it also
  has about 7x as many background false positives as YOLO11n and 209 duplicate
  boxes. A per-model threshold would change this table; I kept one threshold so
  the rows are comparable.
- **YOLO11s did worse than YOLO11n.** Most likely because it trained at batch 8
  (batch 16 did not fit in 4 GB) while YOLO11n used batch 16, with the same
  epochs and learning-rate schedule. I did not tune around this.
- **Transverse cracks (D10) are not learnable from this split.** There are 50
  training boxes and 10 test boxes; every model is near zero.
- **Many "misses" are labelling disagreements.** The India labels mix one big
  box over a damaged area with many small boxes over the same kind of damage.
  In the first image below the model draws one D20 box across the whole lane,
  where the annotator drew a smaller D20 box and several separate D40 boxes, so
  the prediction scores as wrong and most of those boxes as missed.

## Examples (YOLO11n)

White boxes are ground truth, coloured boxes are predictions with score ≥ 0.25.
Picked automatically by `scripts/draw_examples.py`: the images with the most
misses, the most false positives on images without damage, and clean hits.

| Most missed | False positives on a clean road | All correct |
|---|---|---|
| ![](docs/examples/missed_1.jpg) | ![](docs/examples/false_positive_1.jpg) | ![](docs/examples/good_1.jpg) |
| ![](docs/examples/missed_2.jpg) | ![](docs/examples/false_positive_2.jpg) | ![](docs/examples/good_2.jpg) |

## Setup

| | YOLO11n | YOLO11s | RT-DETR-L | Faster R-CNN |
|---|---|---|---|---|
| Framework | Ultralytics 8.4 | Ultralytics 8.4 | Ultralytics 8.4 | torchvision 0.21 |
| Pretrained on | COCO | COCO | COCO | COCO |
| Epochs | 60 | 60 | 30 | 24 |
| Batch | 16 | 8 | 4 | 4 |
| Train time (h) | ~1.0* | 2.5 | 13.8 | 1.7 |

Times are wall-clock on the same laptop. \* The YOLO11n run was interrupted
and resumed, so its time comes from Ultralytics' own log.

All models use 640 px input, seed 0, and keep the checkpoint with the best
validation mAP. Ultralytics models use their default augmentation; Faster R-CNN
uses horizontal flips, SGD with warm-up and cosine decay, and mixed precision.

The split is 70/15/15 by a hash of each file name, so it does not depend on
file order and is the same on every machine. Labels other than the four
classes above (D01, D11, D43, D44, D50, D0w0) are dropped. Images with no
remaining boxes stay in as negatives.

All four models are scored from COCO-format detection files by the same code
(`src/detbench/evaluate.py`, pycocotools underneath), so the numbers do not
depend on each framework's own validator.

## Limitations

- One training run per model, one seed. I have not measured run-to-run
  variance. An earlier Faster R-CNN run (before a fix that skips fp16 overflow
  batches) scored 0.109 instead of 0.101, so differences of about 0.01 mAP
  should not be read as real.
- Hyperparameters are mostly framework defaults, not tuned per model.
- Timings are from one laptop, at batch 1, in PyTorch eager mode. TensorRT or
  ONNX Runtime would change all of them.
- 1,165 test images from one country. These numbers say nothing about other
  roads or cameras.

## Reproduce

Needs Python 3.10+, and a CUDA GPU for training.

```bash
python -m venv .venv && .venv/Scripts/activate   # or source .venv/bin/activate
pip install -e ".[train,dev]"

# RDD2022 India: get India.zip from https://doi.org/10.6084/m9.figshare.21431547
# and unzip it to data/raw/India
detbench prepare --xmls data/raw/India/train/annotations/xmls \
                 --images data/raw/India/train/images --out data/rdd_india

bash scripts/train_all.sh 2>&1 | tee -a runs/train_all.log   # trains and benchmarks all four
detbench report --results results --plot docs/speed_accuracy.png
python scripts/draw_examples.py --pred runs/preds/YOLO11n_test.json --out docs/examples
```

`train_all.sh` can be re-run after an interruption: finished models are skipped
and Ultralytics runs resume from `last.pt`. On Windows it also holds a
keep-awake request, because Modern Standby otherwise pauses training when the
screen turns off.

The evaluator, split, error breakdown and latency code are covered by tests
(`pytest`) that run in CI on Linux and Windows.

## Licence

Code: AGPL-3.0, because it builds on Ultralytics. Dataset and example images:
CC BY-SA 4.0, see [DATA_LICENSE.md](DATA_LICENSE.md).
