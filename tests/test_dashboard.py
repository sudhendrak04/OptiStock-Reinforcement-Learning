"""Check the dashboard's filters and feedback when local results are missing."""

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


def run_dashboard(results_dir: Path, bundled_replay: Path | None = None) -> AppTest:
    bundled_replay = bundled_replay or results_dir / "missing_bundle.json"
    script = (
        "from pathlib import Path\nfrom dashboard.app import main\n"
        f"main(Path({str(results_dir)!r}), bundled_replay=Path({str(bundled_replay)!r}))"
    )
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


def test_agent_replay_steps_all_policies_through_the_same_day(tmp_path):
    first_day = {
        "opening_stock": 5, "pending": [0, 0], "order": 2, "delay": 2,
        "demand": 8, "sales": 5, "unmet_demand": 3, "cost": 11,
        "ending_stock": 0, "received": 0, "discarded": 0, "next_stock": 0,
    }
    second_day = {
        "opening_stock": 0, "pending": [2, 0], "order": 5, "delay": 1,
        "demand": 7, "sales": 0, "unmet_demand": 7, "cost": 26,
        "ending_stock": 0, "received": 0, "discarded": 0, "next_stock": 0,
    }
    policies = {name: [first_day, second_day] for name in ("DQN", "PPO", "Order up to")}
    report = {
        "training_seed": 5002,
        "demand_seed": 6001,
        "scenarios": {"Variable delivery": {"capacity": 10, "policies": policies}},
    }
    (tmp_path / "agent_replay.json").write_text(json.dumps(report), encoding="utf-8")

    app = run_dashboard(tmp_path)
    assert not app.exception
    replay_tab = app.tabs[1]
    assert replay_tab.label == "Agent replay"
    assert [metric.value for metric in replay_tab.metric] == ["2 units"] * 3
    assert replay_tab.subheader[0].value == "Day 1 · Demand for 8 units"

    replay_tab.slider[0].set_value(2).run()
    assert not app.exception
    replay_tab = app.tabs[1]
    assert [metric.value for metric in replay_tab.metric] == ["5 units"] * 3
    assert replay_tab.subheader[0].value == "Day 2 · Demand for 7 units"
    assert sum(markdown.value == "**Final shelf · 0 units**" for markdown in replay_tab.markdown) == 3


def test_bundled_replay_plays_stops_loops_and_resets(tmp_path, monkeypatch):
    from dashboard import app as dashboard

    now = 100.0
    monkeypatch.setattr(dashboard, "monotonic", lambda: now)
    app = run_dashboard(tmp_path, bundled_replay=dashboard.BUNDLED_REPLAY)
    replay = app.tabs[1]
    assert not app.exception
    assert "Bundled replay" in replay.caption[1].value
    assert replay.slider[0].value == 1
    assert replay.button[1].disabled

    replay.button[0].click().run()
    assert app.tabs[1].button[0].disabled
    now += dashboard.PLAYBACK_INTERVAL
    app.run()
    assert app.tabs[1].slider[0].value == 2

    app.tabs[1].button[1].click().run()
    now += dashboard.PLAYBACK_INTERVAL * 2
    app.run()
    assert app.tabs[1].slider[0].value == 2
    assert app.tabs[1].button[1].disabled

    app.tabs[1].slider[0].set_value(30).run()
    app.tabs[1].button[0].click().run()
    now += dashboard.PLAYBACK_INTERVAL
    app.run()
    assert app.tabs[1].slider[0].value == 1
    assert not app.tabs[1].button[1].disabled

    app.tabs[1].selectbox[0].select("Fixed two-day delivery").run()
    assert app.tabs[1].slider[0].value == 1
    assert app.tabs[1].button[1].disabled
    assert not app.exception
