"""Figures for the eight experiments and the OOB bonus."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, ScalarFormatter
import torch


METRIC_TITLES = {"accuracy": "Accuracy", "macro_f1": "Macro F1"}
CURVE_COLORS = ("#2563a6", "#b94c26", "#21815d", "#8d4a9f")
CLASS_COLORS = ("#207093", "#b15b17", "#598623", "#8e55aa", "#d34e61", "#0f8b80", "#9d751a")


def save_figure(fig, stem):
    destination = Path("docs/figures") / f"{stem}.pdf"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, bbox_inches="tight", metadata={"CreationDate": None})
    plt.show()
    plt.close(fig)


def _log_ticks(ax, values, *, rotation=0):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(values))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.tick_params(which="minor", length=0)
    ax.tick_params(axis="x", labelrotation=rotation)


def _macro_f1_detail(ax, labels, scores, *, xlabel):
    positions = list(range(len(scores)))
    color = CURVE_COLORS[1]
    ax.scatter(positions, scores, color=color, s=38, zorder=3)
    for position, score in zip(positions, scores):
        label = f"{score:.5f}".replace(".", ",")
        ax.annotate(label, (position, score), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=9)
    scale = max(max(scores) - min(scores), 0.0001)
    ax.set_xticks(positions, labels)
    ax.set(xlim=(-0.45, len(scores) - 0.55),
           ylim=(min(scores) - 0.35 * scale, max(scores) + 0.55 * scale),
           xlabel=xlabel, title="Macro F1 · приближение")
    ax.grid(axis="y", alpha=0.25)


def tree_depth_curves(rows, best_depth):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), layout="constrained")
    depths = sorted({row["max_depth"] for row in rows})
    for metric, ax in zip(METRIC_TITLES, axes):
        for criterion, color in zip(("gini", "entropy"), CURVE_COLORS):
            data = [row for row in rows if row["criterion"] == criterion]
            for split, style in (("train", "--"), ("validation", "-")):
                ax.plot(depths, [r[split][metric] for r in data], style, marker="o",
                        ms=3.5, color=color, label=f"{criterion.title()} · {split}")
        ax.axvline(best_depth, color="0.55", ls=":", lw=1)
        _log_ticks(ax, depths)
        ax.set(xlabel="max_depth", ylabel=METRIC_TITLES[metric])
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="upper left")
    return fig


def tree_depth_validation(rows, compare_depths=(6, 8)):
    """Compare Gini and Entropy on validation using separate metric scales."""
    fig, (accuracy, macro, detail) = plt.subplots(
        1, 3, figsize=(9.2, 2.9), width_ratios=(1.1, 1.1, 1), layout="constrained"
    )
    series = {
        criterion: sorted((r for r in rows if r["criterion"] == criterion),
                          key=lambda r: r["max_depth"])
        for criterion in ("gini", "entropy")
    }
    depths = [r["max_depth"] for r in series["gini"]]
    for metric, ax in zip(METRIC_TITLES, (accuracy, macro)):
        for (criterion, points), color in zip(series.items(), CURVE_COLORS):
            ax.plot(depths, [r["validation"][metric] for r in points], "-o",
                    color=color, ms=3.5, label=criterion.title())
        _log_ticks(ax, depths)
        ax.tick_params(axis="x", labelsize=8)
        ax.set(xlabel="max_depth", title=f"{METRIC_TITLES[metric]} · validation")
        ax.grid(axis="y", alpha=0.25)
    accuracy.legend(fontsize=8)
    entropy = {r["max_depth"]: r["validation"]["macro_f1"] for r in series["entropy"]}
    _macro_f1_detail(detail, compare_depths, [entropy[d] for d in compare_depths],
                     xlabel="max_depth · Entropy")
    return fig


def decision_regions(tree, x_train, x_val, y_val, labels):
    fig, ax = plt.subplots(figsize=(7.1, 4.4), layout="constrained")
    bounds = torch.cat((x_train, x_val))
    x0, y0 = bounds.min(dim=0).values.tolist()
    x1, y1 = bounds.max(dim=0).values.tolist()
    x_margin, y_margin = (x1 - x0) * 0.035, (y1 - y0) * 0.035
    colors = dict(zip(labels.tolist(), CLASS_COLORS))
    splits = []

    def draw(node, left, right, bottom, top):
        if node.feature is None:
            label = int(tree.classes_[node.value.argmax()])
            ax.add_patch(Rectangle((left, bottom), right - left, top - bottom,
                                   facecolor=colors[label], edgecolor="none", alpha=0.24))
            return
        t = node.threshold
        if node.feature == 0:
            splits.append(([t, t], [bottom, top]))
            draw(node.left, left, t, bottom, top)
            draw(node.right, t, right, bottom, top)
        else:
            splits.append(([left, right], [t, t]))
            draw(node.left, left, right, bottom, t)
            draw(node.right, left, right, t, top)

    draw(tree.root_, x0 - x_margin, x1 + x_margin, y0 - y_margin, y1 + y_margin)
    for x_line, y_line in splits:
        ax.plot(x_line, y_line, color="#344054", ls="--", lw=0.85, zorder=2)
    for label, color in colors.items():
        subset = x_val[y_val == label]
        ax.scatter(subset[:, 0], subset[:, 1], color=color, edgecolor="white", linewidths=0.25,
                   s=15, alpha=0.72, zorder=3)
    handles = [
        Line2D([], [], marker="o", linestyle="none", color=color, markersize=5, label=str(label))
        for label, color in colors.items()
    ]
    ax.legend(handles=handles, ncols=7, fontsize=8, loc="upper right", title="quality · validation",
              title_fontsize=8)
    ax.set(xlabel="alcohol, об. %", ylabel="volatile acidity, г/дм³",
           xlim=(x0 - x_margin, x1 + x_margin), ylim=(y0 - y_margin, y1 + y_margin))
    return fig


def forest_growth(rows, tree_validation, best_count):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), layout="constrained")
    counts = [row["n_estimators"] for row in rows]
    for metric, ax in zip(METRIC_TITLES, axes):
        ax.plot(counts, [row["train"][metric] for row in rows], "--o", ms=3.5,
                color=CURVE_COLORS[0], label="Лес · train")
        ax.plot(counts, [row["validation"][metric] for row in rows], "-o", ms=3.5,
                color=CURVE_COLORS[0], label="Лес · validation")
        ax.axhline(tree_validation[metric], color=CURVE_COLORS[1], ls="--",
                   label="Одно дерево · validation")
        ax.axvline(best_count, color="0.55", ls=":", lw=1)
        _log_ticks(ax, counts, rotation=33)
        ax.set(xlabel="n_estimators", ylabel=METRIC_TITLES[metric])
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="best")
    return fig


def forest_validation(rows, compare_counts=(20, 160)):
    """Show the validation curves and a close-up of two forest sizes."""
    fig, (accuracy, macro, detail) = plt.subplots(
        1, 3, figsize=(9.2, 2.9), width_ratios=(1.1, 1.1, 1), layout="constrained"
    )
    counts = [row["n_estimators"] for row in rows]
    positions = list(range(len(counts)))
    selected = [counts.index(count) for count in compare_counts]
    highlight = CURVE_COLORS[1]

    for metric, ax in zip(METRIC_TITLES, (accuracy, macro)):
        values = [row["validation"][metric] for row in rows]
        ax.plot(positions, values, "-o", ms=3.5, color=CURVE_COLORS[0])
        ax.scatter(selected, [values[i] for i in selected], color=highlight, s=26, zorder=3)
        ax.set_xticks(positions, counts)
        ax.tick_params(axis="x", labelsize=8)
        ax.set(xlabel="Число деревьев", title=f"{METRIC_TITLES[metric]} · validation")
        ax.grid(axis="y", alpha=0.25)

    scores = [rows[i]["validation"]["macro_f1"] for i in selected]
    _macro_f1_detail(detail, compare_counts, scores, xlabel="Число деревьев")
    return fig


def feature_importance(ranking):
    fig, ax = plt.subplots(figsize=(7.1, 4.0), layout="constrained")
    names = [row["feature"] for row in reversed(ranking)]
    weights = [row["importance"] for row in reversed(ranking)]
    ax.barh(names, weights, color=CURVE_COLORS[0], height=0.72)
    ax.set(xlabel="Доля взвешенного уменьшения impurity (MDI)")
    ax.grid(axis="x", alpha=0.24)
    ax.set_axisbelow(True)
    return fig


def oob_curves(rows):
    fig, (ax, coverage) = plt.subplots(1, 2, figsize=(9.2, 3.3), layout="constrained")
    counts = [row["n_estimators"] for row in rows]
    for split, color, label in (("oob", CURVE_COLORS[2], "OOB"), ("validation", CURVE_COLORS[0], "validation")):
        ax.plot(counts, [row[split]["macro_f1"] for row in rows], "-o", ms=3.5, color=color, label=label)
    coverage.plot(counts, [row["oob_coverage"] * 100 for row in rows], "-o", ms=3.5, color=CURVE_COLORS[2])
    coverage.set(ylabel="Покрытие train, %", ylim=(0, 105))
    ax.set(ylabel="Macro F1")
    ax.legend(fontsize=8, loc="lower right")
    for item in (ax, coverage):
        _log_ticks(item, counts, rotation=33)
        item.set(xlabel="n_estimators")
        item.grid(alpha=0.25)
    return fig


def plot_confusion(matrix, labels, model_name):
    fig, ax = plt.subplots(figsize=(5.9, 4.65), layout="constrained")
    row_share = matrix / matrix.sum(dim=1, keepdim=True).clamp_min(1)
    picture = ax.imshow(row_share, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(picture, ax=ax, label="Доля объектов истинного класса")
    label_values = labels.tolist()
    ax.set_xticks(range(len(labels)), label_values)
    ax.set_yticks(range(len(labels)), label_values)
    for i, row in enumerate(matrix.tolist()):
        for j, count in enumerate(row):
            ax.text(j, i, str(count), va="center", ha="center",
                    color="white" if row_share[i, j] >= 0.60 else "#172536", fontsize=9)
    ax.set(xlabel="Предсказанный класс", ylabel="Истинный класс", title=f"Test · {model_name}")
    return fig


def boosting_curves(runs, selected):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), layout="constrained")
    for ax, split in zip(axes, ("train", "validation")):
        for run, color in zip(runs, CURVE_COLORS):
            values = run[split]
            ax.plot(range(len(values)), values, lw=1.35, color=color,
                    label=f"η = {run['learning_rate']:g}")
        ax.set(xlabel="Число деревьев", ylabel="RMSE, МПа", title=split)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[1].plot(selected["n_estimators"], selected["validation_rmse"], "o", ms=5, color="#161b26",
                 label="Выбранный минимум")
    axes[1].legend(fontsize=8, loc="upper right")
    return fig


def boosting_grid(runs, checkpoints, selected):
    fig, ax = plt.subplots(figsize=(8.1, 3.1), layout="constrained")
    values = [[r["validation"][m] for m in checkpoints] for r in runs]
    image = ax.imshow(values, aspect="auto", cmap="YlGnBu_r")
    rgba = image.to_rgba(values)
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            r, g, b = rgba[i, j][:3]
            brightness = 0.2126 * r + 0.7152 * g + 0.0722 * b
            ax.text(j, i, f"{value:.3f}", ha="center", va="center",
                    color="white" if brightness < 0.50 else "#141b2c", fontsize=8.5)
            if (runs[i]["learning_rate"] == selected["learning_rate"]
                    and checkpoints[j] == selected["n_estimators"]):
                ax.add_patch(Rectangle((j - 0.46, i - 0.43), 0.92, 0.86,
                                       fill=False, edgecolor="#f5a94c", lw=1.7))
    ax.set_xticks(range(len(checkpoints)), checkpoints)
    ax.set_yticks(range(len(runs)), [f"{r['learning_rate']:g}" for r in runs])
    ax.set(xlabel="Число деревьев", ylabel="learning_rate", title="Validation RMSE, МПа")
    fig.colorbar(image, ax=ax, pad=0.025)
    return fig


def regression_scatter(actual, predictions):
    fig, axes = plt.subplots(1, len(predictions), figsize=(8.3, 4.05), layout="constrained")
    low = min(float(values.min()) for values in (actual, *predictions.values()))
    high = max(float(values.max()) for values in (actual, *predictions.values()))
    margin = 0.045 * (high - low)
    for ax, (name, predicted) in zip(axes, predictions.items()):
        ax.plot([low, high], [low, high], color="0.30", ls="--", lw=1)
        ax.scatter(actual, predicted, color=CURVE_COLORS[0], edgecolor="white",
                   linewidths=0.35, s=22, alpha=0.69)
        ax.set(xlim=(low - margin, high + margin), ylim=(low - margin, high + margin),
               xlabel="Измеренная прочность, МПа", ylabel="Прогноз, МПа", title=name, aspect="equal")
        ax.grid(alpha=0.22)
    return fig
