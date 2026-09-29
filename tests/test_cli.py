import json

from inpex_predict.cli import main


def test_demo_and_scenario(tmp_path, capsys):
    out = tmp_path / "demo"
    code = main(
        [
            "demo",
            "--out",
            str(out),
            "--years",
            "4",
            "--anchors",
            "none,bps",
            "--beta",
            "static",
            "--level",
            "rw",
            "--horizons",
            "1,4",
        ]
    )
    assert code == 0
    for name in (
        "report.md",
        "model.json",
        "fair_value.csv",
        "forecast.csv",
        "scenario_grid.csv",
        "backtest_metrics.csv",
        "fair_value.png",
        "forecast.png",
        "dashboard_data.json",
    ):
        assert (out / name).exists(), name
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "合成データ" in report and "## 結論" in report
    artifact = json.loads((out / "model.json").read_text(encoding="utf-8"))
    assert artifact["synthetic"] is True

    code = main(["scenario", "--model", str(out / "model.json"), "--oil", "80", "--usdjpy", "150", "--horizon", "2"])
    assert code == 0
    printed = capsys.readouterr().out
    assert "理論株価" in printed


def test_run_without_data_reports_error(tmp_path):
    assert main(["run", "--data-dir", str(tmp_path / "missing"), "--out", str(tmp_path / "r")]) == 1
