import json

from detbench import report
from detbench.cli import main


def run(name, map_, gpu_ms):
    return {
        "model": name,
        "params_m": 3.0,
        "metrics": {"map": map_, "map50": map_ + 0.2, "per_class": {"D00": {"ap50": 0.5}, "D40": {"ap50": None}}},
        "latency": {"gpu": {"p50_ms": gpu_ms}},
    }


def test_tables_sorted_by_map_and_handle_missing(tmp_path):
    for i, r in enumerate([run("small", 0.2, 5.0), run("big", 0.3, 20.0)]):
        (tmp_path / f"{i}.json").write_text(json.dumps(r))
    runs = report.load_results(tmp_path)
    assert [r["model"] for r in runs] == ["big", "small"]
    table = report.summary_table(runs)
    assert "| big | 3.0 | 0.300 | 0.500 | 20.0 | – |" in table
    assert "| small | 0.500 | – |" in report.per_class_table(runs)


def test_plot_and_cli_report(tmp_path, capsys):
    res = tmp_path / "results"
    res.mkdir()
    (res / "a.json").write_text(json.dumps(run("a", 0.25, 8.0)))
    plot = tmp_path / "plot.png"
    main(["report", "--results", str(res), "--plot", str(plot)])
    assert plot.stat().st_size > 1000
    assert "## Overall" in capsys.readouterr().out


def test_deploy_table_compares_against_first_row_per_device():
    rows = [
        {"variant": "PyTorch FP32", "device": "gpu", "size_mb": 5.4, "map": 0.138, "map50": 0.354, "p50_ms": 12.0},
        {"variant": "TensorRT FP16", "device": "gpu", "size_mb": 7.9, "map": 0.137, "map50": 0.353, "p50_ms": 4.0},
        {"variant": "PyTorch FP32", "device": "cpu", "size_mb": 5.4, "map": 0.138, "map50": 0.354, "p50_ms": 80.0},
        {"variant": "OpenVINO INT8", "device": "cpu", "size_mb": 3.2, "map": 0.130, "map50": 0.340, "p50_ms": 20.0},
        {"variant": "ONNX Runtime", "device": "cpu", "size_mb": 10.7, "map": 0.1378, "map50": 0.354, "p50_ms": 40.0},
    ]
    table = report.deploy_table(rows)
    assert "| PyTorch FP32 | GPU | 5.4 | 0.138 | – | 0.354 | 12.0 | 1.0x |" in table
    assert "| TensorRT FP16 | GPU | 7.9 | 0.137 | -0.001 | 0.353 | 4.0 | 3.0x |" in table
    assert "| OpenVINO INT8 | CPU | 3.2 | 0.130 | -0.008 | 0.340 | 20.0 | 4.0x |" in table
    assert "| ONNX Runtime | CPU | 10.7 | 0.138 | 0.000 | 0.354 | 40.0 | 2.0x |" in table  # never "-0.000"
