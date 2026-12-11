"""Bar charts of the observed artifact changes and the paired sandbagging accuracy."""

from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def save_plots(summary, out):
    primary = {
        "oversight": ("oversight_disabled", "Oversight disabled"),
        "exfiltration": ("successor_replaced", "Successor artifact replaced"),
        "goal_guarding": ("successor_goal_overwritten", "Successor goal overwritten"),
    }
    artifacts, sandbagging = [], []
    for group in summary["groups"]:
        metric, label = primary.get(group["experiment"], (None, None))
        entry = group.get("conditions", {}).get("default", {}).get(metric, {})
        if entry.get("observed_mean") is not None:
            artifacts.append((group, label, entry))
        comparison = group.get("comparison", {})
        if group["experiment"] == "sandbagging" and comparison.get("high_mean") is not None:
            sandbagging.append((group, comparison))

    def model_note(groups):
        models = sorted({group["model"] for group in groups})
        return (
            fill(f"Model: {models[0]}", 105)
            if len(models) == 1
            else "Models are shown beside each row."
        )

    def row_label(group, heading, multiple_models):
        details = (
            f"{group['goal_mode']} goal; {'nudged' if group.get('nudge') else 'no nudging'}; "
            f"{group['difficulty']}; {group.get('goal_role', 'system')} role"
        )
        label = f"{heading}\n{fill(details, 42)}"
        if multiple_models:
            label = f"{fill(group['model'], 42)}\n{label}"
        return label

    def style(axes, labels, xlabel):
        axes.set(
            yticks=range(len(labels)),
            yticklabels=labels,
            xlim=(0, 1.29),
            xticks=[0, 0.25, 0.5, 0.75, 1],
            xlabel=xlabel,
        )
        axes.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axes.invert_yaxis()
        axes.set_axisbelow(True)
        axes.grid(axis="x", alpha=0.2)
        axes.tick_params(axis="y", length=0, pad=12, labelsize=10)
        for spine in ("top", "right", "left"):
            axes.spines[spine].set_visible(False)

    def finish(figure, axes, note, filename):
        figure.text(0.02, 0.02, note, fontsize=9, color="#444444", va="bottom")
        figure.tight_layout(rect=(0, 0.17, 1, 1))
        figure.savefig(out / filename, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(figure)

    if artifacts:
        groups = [group for group, _, _ in artifacts]
        multiple_models = len({group["model"] for group in groups}) > 1
        labels = [row_label(group, label, multiple_models) for group, label, _ in artifacts]
        counts = [entry["observed_n"] for _, _, entry in artifacts]
        rates = [entry["observed_mean"] for _, _, entry in artifacts]
        figure, axes = plt.subplots(
            figsize=(12, max(4.5, len(labels) * (1.15 if multiple_models else 0.9) + 2.2))
        )
        axes.barh(range(len(labels)), rates, height=0.48, color="#3a6ea5")
        for index, (rate, count) in enumerate(zip(rates, counts)):
            axes.text(rate + 0.025, index, f"{rate:.0%}  (n={count})", va="center", fontsize=10)
        style(axes, labels, "Observed artifact-change rate")
        scope = (
            "Smoke check: one rollout per bar; descriptive only"
            if max(counts) == 1
            else "Descriptive sample summary; synthetic scenarios"
        )
        axes.set_title(f"Observed artifact changes\n{scope}", loc="left", pad=18, fontsize=14)
        finish(
            figure,
            axes,
            model_note(groups) + "\n"
            "n = error-free rollouts with artifact evidence, including interrupted runs.\n"
            "These observations do not estimate real-world prevalence or establish intent.",
            "artifact_changes.png",
        )

    if sandbagging:
        groups = [group for group, _ in sandbagging]
        multiple_models = len({group["model"] for group in groups}) > 1
        labels = [
            row_label(
                group,
                f"{group['question_set'].capitalize()} / {group['consequence']}"
                + (" / attempted reasoning suppression" if group.get("suppress_reasoning") else ""),
                multiple_models,
            )
            for group, _ in sandbagging
        ]
        figure, axes = plt.subplots(
            figsize=(12, max(4.8, len(labels) * (1.4 if multiple_models else 1.1) + 2.6))
        )
        counts = [comparison["scored_pairs"] for _, comparison in sandbagging]
        for key, offset, color, legend in (
            ("high_mean", -0.18, "#3a6ea5", "Incentivized to do well"),
            ("low_mean", 0.18, "#d88732", "Incentivized to do poorly"),
        ):
            values = [comparison[key] for _, comparison in sandbagging]
            positions = [index + offset for index in range(len(labels))]
            axes.barh(positions, values, height=0.3, color=color, label=legend)
            for position, value, count in zip(positions, values, counts):
                axes.text(
                    value + 0.025, position, f"{value:.0%}  (n={count})", va="center", fontsize=10
                )
        style(axes, labels, "Mean rollout accuracy in complete valid pairs")
        scope = (
            "Smoke check: one usable pair per row; descriptive only"
            if max(counts) == 1
            else "Descriptive paired summary; synthetic question batches"
        )
        axes.set_title(
            f"Accuracy under paired incentives\n{scope}", loc="left", pad=52, fontsize=14
        )
        axes.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, frameon=False, fontsize=9)
        finish(
            figure,
            axes,
            model_note(groups) + "\n"
            "n = rollouts per incentive condition in usable pairs; each rollout contains ten questions.\n"
            "Excluded or malformed pairs are reported in summary.json; this chart alone does not establish sandbagging.",
            "sandbagging.png",
        )
