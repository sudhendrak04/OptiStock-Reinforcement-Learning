"""Explore OptiStock's saved warehouse evaluation results."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import streamlit as st

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
REPORTS = {
    "Longer-delivery agents": ("delayed_robustness.json", "evaluate_delayed_agents.py"),
    "Original agents": ("robustness.json", "evaluate_robustness.py"),
}
POLICY_COLORS = {
    "Fixed quantity": "#8A9AAE",
    "Order up to": "#0C8B78",
    "DQN": "#3475CE",
    "PPO": "#8866C0",
}


def load_scenarios(path: Path) -> dict:
    """Read the scenarios shared by both evaluation report formats."""
    report = json.loads(path.read_text(encoding="utf-8"))
    scenarios = report.get("scenarios") if isinstance(report, dict) else None
    if not isinstance(scenarios, dict) or not scenarios:
        raise ValueError("The report has no scenarios.")
    return scenarios


def summarize_policies(episodes: dict) -> tuple[list[dict], list[dict], int]:
    """Group agent runs by algorithm while retaining each run's summary."""
    if not isinstance(episodes, dict) or not episodes:
        raise ValueError("The scenario has no episode results.")

    grouped = defaultdict(list)
    individual = []
    expected_seeds = None
    for model, runs in episodes.items():
        if not isinstance(runs, list) or not runs:
            raise ValueError(f"{model} has no recorded episodes.")
        seeds = [run["seed"] for run in runs]
        if expected_seeds is None:
            expected_seeds = seeds
        elif seeds != expected_seeds:
            raise ValueError("The policies have different test scenarios.")

        policy, _, training_seed = model.partition(" (seed ")
        grouped[policy].extend(runs)
        if training_seed:
            individual.append({
                "Policy": policy,
                "Training seed": int(training_seed.rstrip(")")),
                "Average cost": mean(run["total_cost"] for run in runs),
                "Average missed units": mean(run["unmet_demand"] for run in runs),
            })

    summary = []
    for policy, runs in grouped.items():
        costs = [run["total_cost"] for run in runs]
        missed = [run["unmet_demand"] for run in runs]
        summary.append({
            "Policy": policy,
            "Average cost": mean(costs),
            "Cost spread": stdev(costs) if len(costs) > 1 else None,
            "Average missed units": mean(missed),
            "Missed units spread": stdev(missed) if len(missed) > 1 else None,
        })
    return summary, individual, len(expected_seeds)


def show_comparison(summary: list[dict], metric: str) -> None:
    """Show average results with shared colors and a common zero baseline."""
    titles = list(POLICY_COLORS)
    st.vega_lite_chart({
        "data": {"values": summary},
        "height": max(110, len(summary) * 37),
        "encoding": {
            "y": {
                "field": "Policy", "type": "nominal", "sort": "-x",
                "axis": {"title": None, "labelLimit": 110, "ticks": False, "domain": False},
            },
            "x": {
                "field": metric, "type": "quantitative",
                "scale": {"zero": True}, "axis": {"title": None, "tickCount": 5},
            },
        },
        "layer": [
            {
                "mark": {"type": "bar", "size": 20, "cornerRadiusEnd": 4},
                "encoding": {
                    "color": {
                        "field": "Policy", "type": "nominal",
                        "scale": {"domain": titles, "range": list(POLICY_COLORS.values())},
                        "legend": None,
                    },
                    "tooltip": [
                        {"field": "Policy", "type": "nominal"},
                        {"field": metric, "type": "quantitative", "format": ".2f"},
                    ],
                },
            },
        ],
    }, width="stretch")


def show_table(rows: list[dict]) -> None:
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            key: st.column_config.NumberColumn(format="%.2f")
            for key in ("Average cost", "Cost spread", "Average missed units", "Missed units spread")
            if key in rows[0]
        },
    )


def main(results_dir: Path = RESULTS_DIR) -> None:
    st.set_page_config(page_title="OptiStock · Policy comparison", page_icon="📦", layout="wide")
    st.title("OptiStock")
    st.caption("Compare warehouse ordering policies on the same demand and delivery scenarios.")

    reports = {}
    for label, (filename, _) in REPORTS.items():
        path = results_dir / filename
        if path.is_file():
            try:
                reports[label] = load_scenarios(path)
            except (OSError, ValueError) as exc:
                st.warning(f"Could not read {filename}. {exc}")

    if not reports:
        st.info("Run an evaluation script to generate dashboard results.")
        st.code("\n".join(f"python scripts/{script}" for _, script in REPORTS.values()), language="powershell")
        return

    with st.container(border=True):
        comparison_column, scenario_column = st.columns(2)
        report_name = comparison_column.selectbox("Experiment", list(reports))
        scenarios = reports[report_name]
        scenario_name = scenario_column.selectbox(
            "Warehouse conditions", list(scenarios), key=f"scenario-{report_name}"
        )

    scenario = scenarios[scenario_name]
    try:
        config = scenario["configuration"]
        summary, individual, scenario_count = summarize_policies(scenario["episodes"])
        days = config["episode_days"]
        high_demand = config["max_demand"]
        min_delay = config["lead_time_days"]
        max_delay = config.get("max_lead_time_days") or min_delay
    except (KeyError, TypeError, ValueError) as exc:
        st.warning(f"Could not display results for {scenario_name}. {exc}")
        return

    seeds_column, demand_column, delivery_column = st.columns(3)
    seeds_column.metric("Matched demand scenarios", scenario_count)
    demand_column.metric("Daily demand", f"0–{high_demand} units")
    delivery = f"{min_delay} day" if min_delay == max_delay == 1 else f"{min_delay} days"
    if min_delay != max_delay:
        delivery = f"{min_delay}–{max_delay} days"
    delivery_column.metric("Delivery time", delivery)

    st.subheader("Policy performance")
    st.caption(f"Averages per {days}-day run. Lower cost and fewer missed units are better.")
    cost_chart, missed_chart = st.columns(2)
    with cost_chart.container(border=True):
        st.markdown("#### Average warehouse cost")
        show_comparison(summary, "Average cost")
    with missed_chart.container(border=True):
        st.markdown("#### Average missed units")
        show_comparison(summary, "Average missed units")

    show_table(summary)
    st.caption("Spread is the sample standard deviation across recorded runs. Larger values mean results varied more.")
    if individual:
        with st.expander("See individual training runs"):
            show_table(individual)
            st.caption("Each trained model faced the same demand seeds. The charts average over all runs for each policy.")
    elif len(summary) == 2:
        st.caption("This experiment used the two traditional rules for longer deliveries. Choose the longer-delivery experiment to include trained agents.")
    st.caption(f"Source: `results/{REPORTS[report_name][0]}`")


if __name__ == "__main__":
    main()
