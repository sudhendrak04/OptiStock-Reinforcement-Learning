"""Explore OptiStock's saved warehouse evaluation results."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from time import monotonic

import streamlit as st

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
BUNDLED_REPLAY = Path(__file__).resolve().parent / "data" / "agent_replay.json"
PLAYBACK_INTERVAL = 1.5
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


def show_saved_comparison(results_dir: Path) -> None:
    reports = {}
    for label, (filename, _) in REPORTS.items():
        path = results_dir / filename
        if path.is_file():
            try:
                reports[label] = load_scenarios(path)
            except (OSError, ValueError) as exc:
                st.warning(f"Could not read {filename}. {exc}")

    if not reports:
        st.info("Open Agent replay for the bundled example or run an evaluation script to generate dashboard results.")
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


REPLAY_STYLE = """
<style>
.replay-shelf {
    display: grid;
    grid-template-columns: repeat(var(--shelf-capacity), minmax(0, 1fr));
    gap: 4px;
    margin: 0.4rem 0 0.6rem;
}
.replay-shelf span {
    height: 1.25rem;
    border-radius: 3px;
    background: color-mix(in srgb, currentColor 13%, transparent);
}
.replay-shelf .occupied {
    background: var(--slot-fill);
}
</style>
"""


def show_shelf(opening_stock: int, capacity: int, policy: str) -> None:
    """Draw one shelf slot per unit of warehouse capacity."""
    slots = '<span class="occupied"></span>' * opening_stock
    slots += "<span></span>" * (capacity - opening_stock)
    st.html(
        f'<div class="replay-shelf" role="img" aria-label="{opening_stock} of {capacity} spaces filled" '
        f'style="--shelf-capacity: {capacity}; --slot-fill: {POLICY_COLORS[policy]}">{slots}</div>'
    )


def mark_replay_interaction() -> None:
    st.session_state.replay_last_tick = monotonic()


def set_replay_playing(playing: bool) -> None:
    st.session_state.replay_playing = playing
    mark_replay_interaction()


def reset_replay_conditions() -> None:
    st.session_state.replay_day = 1
    set_replay_playing(False)


def show_agent_replay(results_dir: Path, bundled_replay: Path) -> None:
    """Load a recorded replay and let the viewer step or play through it."""
    path = results_dir / "agent_replay.json"
    using_bundled = not path.is_file()
    if using_bundled:
        path = bundled_replay
    if not path.is_file():
        st.info("Generate the replay after training the longer-delivery agents.")
        st.code("python scripts/generate_agent_replay.py", language="powershell")
        return

    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        scenarios = report["scenarios"]
        if not scenarios:
            raise ValueError("The replay has no warehouse scenarios.")
        training_seed = int(report["training_seed"])
        demand_seed = int(report["demand_seed"])
    except (OSError, KeyError, TypeError, ValueError) as exc:
        st.warning(f"Could not read the agent replay. {exc}")
        return

    st.session_state.setdefault("replay_day", 1)
    st.session_state.setdefault("replay_playing", False)
    selected = st.selectbox(
        "Replay conditions", list(scenarios), on_change=reset_replay_conditions
    )
    scenario = scenarios[selected]
    policy_names = ("DQN", "PPO", "Order up to")
    try:
        capacity = int(scenario["capacity"])
        runs = [scenario["policies"][name] for name in policy_names]
        demand = [row["demand"] for row in runs[0]]
        if not demand or any([row["demand"] for row in run] != demand for run in runs[1:]):
            raise ValueError("The replay needs complete, matched demand for all three policies.")
    except (KeyError, TypeError, ValueError) as exc:
        st.warning(f"Could not display the selected replay. {exc}")
        return

    st.caption(f"DQN and PPO training seed {training_seed} · Shared demand seed {demand_seed}")
    if using_bundled:
        st.caption("Bundled replay from the OptiStock evaluation.")
    playing = st.session_state.replay_playing and len(demand) > 1
    if len(demand) > 1:
        start, stop, _ = st.columns((1, 1, 4))
        start.button("Start", type="primary", disabled=playing, on_click=set_replay_playing, args=(True,))
        stop.button("Stop", disabled=not playing, on_click=set_replay_playing, args=(False,))
    st.html(REPLAY_STYLE)

    @st.fragment(run_every=PLAYBACK_INTERVAL if playing else None)
    def playback() -> None:
        if st.session_state.replay_day > len(demand):
            st.session_state.replay_day = 1
        now = monotonic()
        if (
            len(demand) > 1
            and st.session_state.replay_playing
            and now - st.session_state.replay_last_tick >= PLAYBACK_INTERVAL
        ):
            st.session_state.replay_day = st.session_state.replay_day % len(demand) + 1
            st.session_state.replay_last_tick = now
        if len(demand) > 1:
            st.slider("Day", min_value=1, max_value=len(demand), key="replay_day", on_change=mark_replay_interaction)
        day = st.session_state.replay_day
        st.subheader(f"Day {day} · Demand for {demand[day - 1]} units")
        show_replay_day(day, capacity, policy_names, runs)

    playback()


def show_replay_day(day: int, capacity: int, policy_names: tuple[str, ...], runs: list[list[dict]]) -> None:
    for column, name, run in zip(st.columns(3), policy_names, runs, strict=True):
        row = run[day - 1]
        with column.container(border=True):
            st.markdown(f"#### {name}")
            st.markdown(f"**Opening shelf · {row['opening_stock']} of {capacity} units**")
            show_shelf(row["opening_stock"], capacity, name)
            arrivals = ", ".join(
                f"{units} on day {day + offset}"
                for offset, units in enumerate(row["pending"], start=1) if units
            )
            st.caption(f"Already on the way · {arrivals or 'none'}")

            st.metric("Ordered", f"{row['order']} units")
            if row["order"]:
                st.caption(f"Today's order is due on day {day + row['delay']}.")

            st.markdown(f"**{row['sales']} sold · {row['unmet_demand']} missed**")
            st.caption(f"Daily cost {row['cost']:g}")
            if day < len(run):
                st.markdown(f"**Next opening · {row['next_stock']} units**")
                st.caption(f"{row['ending_stock']} left today + {row['received']} received tomorrow")
                if row["discarded"]:
                    st.caption(f"{row['discarded']} delivery units exceeded shelf capacity.")
            else:
                st.markdown(f"**Final shelf · {row['ending_stock']} units**")

def main(results_dir: Path = RESULTS_DIR, *, bundled_replay: Path = BUNDLED_REPLAY) -> None:
    st.set_page_config(page_title="OptiStock · Policy comparison", page_icon="📦", layout="wide")
    st.title("OptiStock")
    st.caption("Compare warehouse ordering policies on the same demand and delivery scenarios.")
    has_comparisons = any((results_dir / filename).is_file() for filename, _ in REPORTS.values())
    default_tab = "Policy comparison" if has_comparisons else "Agent replay"
    comparison_tab, replay_tab = st.tabs(("Policy comparison", "Agent replay"), default=default_tab)
    with comparison_tab:
        show_saved_comparison(results_dir)
    with replay_tab:
        show_agent_replay(results_dir, bundled_replay)


if __name__ == "__main__":
    main()
