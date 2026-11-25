"""Faster R-CNN pieces shared by the train and benchmark scripts."""

import json
from pathlib import Path

import torch
from PIL import Image
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.v2 import functional as F


class CocoDetDataset(torch.utils.data.Dataset):
    """Reads our COCO json. Labels are category ids (1..4); 0 is background."""

    def __init__(self, ann_file, img_dir, train=False):
        coco = json.loads(Path(ann_file).read_text())
        self.img_dir, self.train = Path(img_dir), train
        self.images = coco["images"]
        self.anns = {i["id"]: [] for i in self.images}
        for a in coco["annotations"]:
            self.anns[a["image_id"]].append(a)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        info = self.images[idx]
        img = F.to_image(Image.open(self.img_dir / info["file_name"]).convert("RGB"))
        img = F.to_dtype(img, torch.float32, scale=True)
        anns = self.anns[info["id"]]
        boxes = torch.tensor(
            [[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in anns)], dtype=torch.float32
        ).reshape(-1, 4)
        labels = torch.tensor([a["category_id"] for a in anns], dtype=torch.int64)
        if self.train and torch.rand(1) < 0.5:
            img = img.flip(-1)
            boxes[:, [0, 2]] = info["width"] - boxes[:, [2, 0]]
        return img, {"boxes": boxes, "labels": labels, "image_id": info["id"]}


def collate(batch):
    return tuple(zip(*batch, strict=True))


def build_model(num_classes=4, imgsz=640, pretrained=True):
    model = fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT" if pretrained else None, min_size=imgsz, max_size=imgsz)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)
    # keep low-score boxes so mAP sees the whole precision/recall curve
    model.roi_heads.score_thresh = 0.001
    model.roi_heads.detections_per_img = 100
    return model


@torch.no_grad()
def predict_coco(model, ann_file, img_dir, dev, batch=8, workers=0):
    model.eval()
    ds = CocoDetDataset(ann_file, img_dir)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, collate_fn=collate)
    dets = []
    for imgs, targets in loader:
        outs = model([i.to(dev) for i in imgs])
        for out, t in zip(outs, targets, strict=True):
            for box, score, label in zip(
                out["boxes"].tolist(), out["scores"].tolist(), out["labels"].tolist(), strict=True
            ):
                x1, y1, x2, y2 = box
                dets.append(
                    {
                        "image_id": t["image_id"],
                        "category_id": int(label),
                        "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                        "score": round(score, 5),
                    }
                )
    return dets


def count_params_m(model):
    return round(sum(p.numel() for p in model.parameters()) / 1e6, 2)


__all__ = ["CocoDetDataset", "build_model", "collate", "count_params_m", "predict_coco"]
