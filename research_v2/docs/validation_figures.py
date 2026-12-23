from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BIGSOL = ROOT / "experiments/bigsol_validation"
MLP = ROOT / "experiments/mlp_baseline"
FIGURES = ROOT / "docs/figures/bigsol_validation"
COLORS = {"CatBoost": "#266e63", "LightGBM": "#517fc2", "GNN": "#be7332",
          "Hybrid": "#963b70", "Consensus": "#595c75", "MLP": "#404d33"}
LABELS = {"GNN": "GINE", "Consensus": "Ensemble"}


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=170, facecolor="white")
    plt.close(fig)


def plot_intervals():
    ci = pd.read_csv(BIGSOL / "paired_bootstrap.csv")
    data = ci.query("split == 'scaffold' and unit == 'publication_cluster'")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True, layout="constrained")
    others = ["CatBoost", "LightGBM", "GNN", "Consensus"]
    for ax, cohort, label in zip(axes, ("all", "novel_scaffold"), ("Вся панель · n=251", "Новые каркасы · n=156")):
        rows = data[data.cohort.eq(cohort)]
        for y, model in enumerate(others):
            item = rows[((rows.left.eq(model)) & rows.right.eq("Hybrid"))
                        | (rows.left.eq("Hybrid") & rows.right.eq(model))].iloc[0]
            value, lower, upper = item[["delta_rmse", "ci95_low", "ci95_high"]]
            if item.right == "Hybrid":
                value, lower, upper = -value, -upper, -lower
            ax.hlines(y, lower, upper, color=COLORS[model], linewidth=2)
            ax.scatter(value, y, color=COLORS[model], zorder=3)
        ax.axvline(0, color="#666666", linestyle="--", linewidth=1)
        ax.set_yticks(range(len(others)), [LABELS.get(name, name) for name in others])
        ax.set_title(label)
        ax.set_xlabel("RMSE Hybrid − RMSE другой модели, logS")
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("Парные разности и 95%-е интервалы по кластерам публикаций")
    save(fig, "paired_rmse.png")


def plot_analogs():
    original = pd.read_csv(BIGSOL / "original_analog_accuracy.csv").query("split == 'scaffold'")
    small = pd.read_csv(BIGSOL / "small_gap_analog_accuracy.csv").query("split == 'scaffold'")
    panels = [(original, "Разница ≥1 logS"), (small, "Разница <1 logS")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, (table, title) in zip(axes, panels):
        labels = [LABELS.get(name, name) for name in table.model]
        ax.barh(labels, table.accuracy, color=[COLORS[name] for name in table.model])
        for i, row in enumerate(table.itertuples()):
            ax.text(row.accuracy + .025, i, f"{row.correct}/{row.n}", va="center")
        ax.invert_yaxis()
        ax.set_xlim(0, 1.18)
        ax.set_xticks(np.arange(0, 1.01, .25), ["0%", "25%", "50%", "75%", "100%"])
        ax.set_title(f"{title} · работ: {int(table.publications.iloc[0])}")
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("Как часто модель определяет более растворимый аналог")
    save(fig, "analog_direction.png")


def plot_mlp():
    data = pd.read_csv(MLP / "metrics.csv")
    cols = ("mae", "rmse", "r2")
    data.groupby(["split", "model"])[list(cols)].agg(["mean", "std"]).to_csv(MLP / "summary.csv")
    models = ["CatBoost", "LightGBM", "MLP", "GNN", "Hybrid"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, split in zip(axes, ("random", "scaffold")):
        for index, name in enumerate(models):
            rows = data.query("split == @split and model == @name").sort_values("seed")
            ax.scatter(np.linspace(index - .1, index + .1, len(rows)), rows.rmse,
                       color=COLORS[name], alpha=.55, s=35)
            ax.hlines(rows.rmse.mean(), index - .25, index + .25, color=COLORS[name], linewidth=2.6)
        ax.set_xticks(range(len(models)), [LABELS.get(name, name) for name in models])
        ax.set_title(split)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("RMSE AqSolDB, logS")
    fig.suptitle("Дескрипторная MLP и существующие модели · три seed на разбиение")
    save(fig, "mlp_rmse.png")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    plot_intervals()
    plot_analogs()
    plot_mlp()


if __name__ == "__main__":
    main()
