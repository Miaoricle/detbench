"""Command line entry point: detbench {prepare,evaluate,report}."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from detbench import dataset, errors, evaluate, report


def _prepare(a: argparse.Namespace) -> None:
    m = dataset.prepare(a.xmls, a.images, a.out, seed=a.seed)
    for split, info in m["splits"].items():
        print(f"{split:5}  {info['images']:5} images  ({info['background_images']} without damage)  {info['boxes']}")
    if m["dropped_labels"]:
        print("dropped labels outside the 4 classes:", m["dropped_labels"])
    if m["missing_images"]:
        print("annotations without an image:", m["missing_images"])


def _evaluate(a: argparse.Namespace) -> None:
    dets = evaluate.load_detections(a.pred)
    metrics = evaluate.evaluate(a.gt, dets)
    gt = json.loads(Path(a.gt).read_text(encoding="utf-8"))
    err = errors.analyse(gt, dets, score_thr=a.score_thr)
    print(json.dumps({"metrics": metrics, "errors": err}, indent=1))


def _report(a: argparse.Namespace) -> None:
    runs = report.load_results(a.results)
    print("## Overall\n\n" + report.summary_table(runs) + "\n\n## AP50 per class\n\n" + report.per_class_table(runs))
    if a.plot:
        report.plot_speed_accuracy(runs, a.plot)
        print(f"\nplot written to {a.plot}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="detbench")
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("prepare", help="build the train/val/test split from raw VOC data")
    s.add_argument("--xmls", type=Path, required=True)
    s.add_argument("--images", type=Path, required=True)
    s.add_argument("--out", type=Path, default=Path("data/rdd_india"))
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=_prepare)

    s = sub.add_parser("evaluate", help="score a COCO detections file against ground truth")
    s.add_argument("--gt", type=Path, required=True)
    s.add_argument("--pred", type=Path, required=True)
    s.add_argument("--score-thr", type=float, default=0.25, help="threshold for the error breakdown only")
    s.set_defaults(fn=_evaluate)

    s = sub.add_parser("report", help="markdown tables (and a plot) from results/*.json")
    s.add_argument("--results", type=Path, default=Path("results"))
    s.add_argument("--plot", type=Path)
    s.set_defaults(fn=_report)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
