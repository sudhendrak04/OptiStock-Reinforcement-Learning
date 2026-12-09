"""Check the dashboard's filters and feedback when local results are missing."""

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


def run_dashboard(results_dir: Path) -> AppTest:
    script = f"from pathlib import Path\nfrom dashboard.app import main\nmain(Path({str(results_dir)!r}))"
    return AppTest.from_string(script).run()


def test_dashboard_handles_missing_and_empty_reports(tmp_path):
    (tmp_path / "robustness.json").write_text('{"scenarios": {}}', encoding="utf-8")
    app = run_dashboard(tmp_path)
    assert not app.exception
    assert "has no scenarios" in app.warning[0].value
    assert "generate dashboard results" in app.info[0].value
    assert not app.selectbox


def test_dashboard_filters_and_groups_training_runs(tmp_path):
    config = {"episode_days": 30, "max_demand": 8, "lead_time_days": 1, "max_lead_time_days": 3}

    def episodes(cost, missed):
        return [{"seed": 6001, "total_cost": cost, "unmet_demand": missed}]

    report = {
        "scenarios": {
            "Variable delivery": {
                "configuration": config,
                "episodes": {
                    "Order up to": episodes(20, 4),
                    "DQN (seed 5001)": episodes(22, 5),
                    "DQN (seed 5002)": episodes(24, 7),
                },
            },
            "Two-day delivery": {
                "configuration": {**config, "lead_time_days": 2, "max_lead_time_days": None},
                "episodes": {"Order up to": episodes(10, 2)},
            },
        },
    }
    (tmp_path / "delayed_robustness.json").write_text(json.dumps(report), encoding="utf-8")
    app = run_dashboard(tmp_path)
    assert not app.exception
    summary = app.dataframe[0].value.set_index("Policy")
    assert summary.loc["DQN", "Average cost"] == 23
    assert summary.loc["DQN", "Average missed units"] == 6
    assert app.dataframe[1].value["Training seed"].tolist() == [5001, 5002]

    app.selectbox[1].select("Two-day delivery").run()
    assert not app.exception
    assert app.metric[2].value == "2 days"
    assert app.dataframe[0].value["Average cost"].tolist() == [10]
