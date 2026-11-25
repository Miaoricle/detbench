import json
from collections import Counter

import pytest
from PIL import Image

from detbench.dataset import assign_split, build_coco, keep_classes, prepare, to_yolo_lines
from detbench.voc import Annotation, Box


def ann(name="a.jpg", boxes=()):
    return Annotation(name, 100, 200, tuple(boxes))


def test_assign_split_is_deterministic_and_seeded():
    names = [f"India_{i:06d}.jpg" for i in range(2000)]
    first = [assign_split(n) for n in names]
    assert first == [assign_split(n) for n in names]
    assert first != [assign_split(n, seed=1) for n in names]


def test_assign_split_ratios_roughly_hold():
    counts = Counter(assign_split(f"img_{i}.jpg") for i in range(20000))
    assert counts["train"] / 20000 == pytest.approx(0.70, abs=0.015)
    assert counts["val"] / 20000 == pytest.approx(0.15, abs=0.015)
    assert counts["test"] / 20000 == pytest.approx(0.15, abs=0.015)


def test_assign_split_rejects_bad_ratios():
    with pytest.raises(ValueError):
        assign_split("x", ratios=(0.5, 0.2, 0.2))


def test_keep_classes_counts_dropped():
    a, dropped = keep_classes(ann(boxes=[Box("D00", (0, 0, 5, 5)), Box("D44", (0, 0, 5, 5))]))
    assert [b.label for b in a.boxes] == ["D00"]
    assert dropped == 1


def test_to_yolo_lines():
    lines = to_yolo_lines(ann(boxes=[Box("D40", (0, 0, 50, 100))]))
    assert lines == ["3 0.250000 0.250000 0.500000 0.500000"]


def test_build_coco_ids_and_boxes():
    coco = build_coco([ann("b.jpg", [Box("D10", (10, 10, 30, 50))]), ann("a.jpg")])
    assert [i["file_name"] for i in coco["images"]] == ["a.jpg", "b.jpg"]
    (a,) = coco["annotations"]
    assert a["image_id"] == 2
    assert a["category_id"] == 2
    assert a["bbox"] == [10, 10, 20, 40]
    assert a["area"] == 800
    assert [c["name"] for c in coco["categories"]] == ["D00", "D10", "D20", "D40"]


def test_prepare_end_to_end(tmp_path):
    xml_dir, img_dir, out = tmp_path / "xmls", tmp_path / "images", tmp_path / "out"
    xml_dir.mkdir()
    img_dir.mkdir()
    for i in range(30):
        name = f"img_{i:03d}.jpg"
        Image.new("RGB", (64, 48)).save(img_dir / name)
        objs = (
            ""
            if i % 3 == 0
            else (
                "<object><name>D00</name><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>30</xmax><ymax>40</ymax></bndbox></object>"
                "<object><name>D43</name><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>3</xmax><ymax>4</ymax></bndbox></object>"
            )
        )
        # size 0 forces prepare() to read the real size from the image
        (xml_dir / f"img_{i:03d}.xml").write_text(
            f"<annotation><filename>{name}</filename><size><width>0</width><height>0</height></size>{objs}</annotation>"
        )
    # an annotation whose image is missing is skipped, not fatal
    (xml_dir / "ghost.xml").write_text("<annotation><filename>ghost.jpg</filename></annotation>")

    m = prepare(xml_dir, img_dir, out)

    assert m["missing_images"] == 1
    assert m["dropped_labels"] == {"D43": 20}
    assert sum(s["images"] for s in m["splits"].values()) == 30
    all_files = [f for s in m["splits"].values() for f in s["files"]]
    assert len(all_files) == len(set(all_files)) == 30

    for split, info in m["splits"].items():
        coco = json.loads((out / "coco" / f"{split}.json").read_text())
        assert len(coco["images"]) == info["images"]
        assert all(i["width"] == 64 and i["height"] == 48 for i in coco["images"])
        assert len(list((out / "images" / split).iterdir())) == info["images"]
        assert len(list((out / "labels" / split).iterdir())) == info["images"]

    assert "names:" in (out / "data.yaml").read_text()
    # running twice gives the same result
    assert prepare(xml_dir, img_dir, out)["splits"] == m["splits"]
