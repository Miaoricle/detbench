import pytest

from detbench.boxes import clip, iou, xywh_to_xyxy, xyxy_to_xywh, xyxy_to_yolo
from detbench.voc import parse_voc

XML = """<annotation>
  <filename>India_000001.jpg</filename>
  <size><width>720</width><height>720</height><depth>3</depth></size>
  <object><name>D00</name><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>110</xmax><ymax>220</ymax></bndbox></object>
  <object><name>D40</name><bndbox><xmin>700.5</xmin><ymin>700</ymin><xmax>800</xmax><ymax>760</ymax></bndbox></object>
  <object><name>D20</name><bndbox><xmin>50</xmin><ymin>50</ymin><xmax>50</xmax><ymax>90</ymax></bndbox></object>
  <object><name>D44</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>5</xmax><ymax>5</ymax></bndbox></object>
</annotation>"""


def test_iou_identical_disjoint_and_partial():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    # 5x10 overlap, union 150
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_iou_degenerate_box_is_zero():
    assert iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0


def test_conversions_round_trip():
    box = (10.0, 20.0, 110.0, 220.0)
    assert xywh_to_xyxy(xyxy_to_xywh(box)) == box
    assert xyxy_to_yolo(box, 200, 400) == pytest.approx((0.3, 0.3, 0.5, 0.5))


def test_clip():
    assert clip((-5, -5, 800, 50), 720, 720) == (0, 0, 720, 50)


def test_parse_voc_clips_and_drops_zero_area():
    ann = parse_voc(XML)
    assert ann.filename == "India_000001.jpg"
    assert (ann.width, ann.height) == (720, 720)
    labels = [b.label for b in ann.boxes]
    # D20 box has zero width and is dropped; unknown labels are kept here
    # (class filtering happens later in dataset.keep_classes)
    assert labels == ["D00", "D40", "D44"]
    assert ann.boxes[1].xyxy == (700.5, 700, 720, 720)


def test_parse_voc_from_file(tmp_path):
    p = tmp_path / "a.xml"
    p.write_text(XML)
    assert parse_voc(p).filename == "India_000001.jpg"
