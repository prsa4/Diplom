from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures/analog_ranking_extended"
MODELS = ["CatBoost", "LightGBM", "GINE", "Hybrid", "MLP", "Ensemble"]
COLORS = ["#21695f", "#3975ab", "#ac512d", "#8d3e72", "#5e6946", "#625f78"]
ASSAYS = {"AstraZeneca equilibrium pH 7.4": "AstraZeneca, pH 7,4",
          "Biogen kinetic pH 6.8": "Biogen, pH 6,8"}


def save(fig, name):
    fig.savefig(OUT / name, dpi=170, facecolor="white")
    plt.close(fig)


def primary(comparison):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), sharey=True, layout="constrained")
    for ax, (panel, title) in zip(axes, ASSAYS.items()):
        source = comparison.query("panel == @panel and similarity_band == 'primary_ge_0.7' and min_abs_gap == 0")
        for i, (name, color) in enumerate(zip(MODELS, COLORS)):
            row = source[source.model.eq(name)].iloc[0]
            if row.n_pairs:
                ax.scatter(row.accuracy, i, color=color, zorder=3)
                ax.text(row.accuracy + .015, i - .23, f"{row.correct}/{row.n_pairs}", fontsize=8)
                if pd.notna(row.ci95_low):
                    ax.hlines(i, row.ci95_low, row.ci95_high, color=color, linewidth=1.6)
        ax.set_title(title)
        ax.axvline(.5, linestyle="--", color="#888888")
        ax.set_xlim(.15, 1.08)
        ax.set_yticks(range(len(MODELS)), MODELS)
        ax.set_xlabel("Доля правильных сравнений")
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("Основной порог Tanimoto ≥ 0,7 · 95%-е интервалы по кластерам")
    save(fig, "model_accuracy.png")


def sensitivity(comparison):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7), sharey=True, layout="constrained")
    for column, (panel, title) in enumerate(ASSAYS.items()):
        source = comparison.query("panel == @panel")
        for ax, data, key, categories, display in [
            (axes[0, column], source.query("min_abs_gap == 0"), "similarity_band",
             ["0.6-0.7", "0.7-0.8", "ge_0.8"], ["0,6–0,7", "0,7–0,8", "≥0,8"]),
            (axes[1, column], source.query("similarity_band == 'primary_ge_0.7'"), "min_abs_gap",
             [0., .3, .5, 1.], ["Все", "≥0,3", "≥0,5", "≥1,0"]),
        ]:
            for name, color in zip(MODELS, COLORS):
                rows = data[data.model.eq(name)].set_index(key).reindex(categories)
                ax.plot(np.arange(len(categories)), rows.accuracy, "o-", color=color, label=name, markersize=4)
            sample = data[data.model.eq(MODELS[0])].set_index(key).reindex(categories)
            ax.set_xticks(np.arange(len(categories)), [f"{label}\nn={n:.0f}" for label, n in zip(display, sample.n_pairs)])
            ax.set_ylim(.25, 1.03)
            ax.grid(axis="y", alpha=.2)
        axes[0, column].set_title(title)
        axes[0, column].set_xlabel("Сходство Tanimoto")
        axes[1, column].set_xlabel("Минимальный |ΔlogS|, Tanimoto ≥0,7")
    axes[0, 0].set_ylabel("Доля правильных сравнений")
    axes[1, 0].set_ylabel("Доля правильных сравнений")
    axes[0, -1].legend(loc="lower right", fontsize=8)
    save(fig, "similarity_and_gap.png")


def retrieval():
    data = pd.read_csv(ROOT / "experiments/top5_summary_extended.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5), sharey=True, layout="constrained")
    for ax, (panel, title) in zip(axes, ASSAYS.items()):
        order = ["Tanimoto", *MODELS, "Known experimental"]
        sample = data.query("panel == @panel and threshold == '1_0'").set_index("ranker").loc[order]
        ax.barh(range(len(order)), sample.top1_hits / sample.queries, color=["#808080", *COLORS, "#454545"])
        ax.axvline(sample.shortlist_has.iloc[0] / sample.queries.iloc[0], color="#343434", linestyle="--")
        for i, row in enumerate(sample.itertuples()):
            ax.text(row.top1_hits / row.queries + .012, i, f"{row.top1_hits}/{row.queries}", va="center", fontsize=8)
        ax.set_yticks(range(len(order)), ["Танимото", *MODELS, "Известный logS"])
        ax.set_xlabel("Доля запросов с улучшением ≥1 logS на первом месте")
        ax.set_xlim(0, .8)
        ax.set_title(title)
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("Ранжирование одних и тех же пяти кандидатов")
    save(fig, "top5_ranking.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    comparison = pd.read_csv(ROOT / "experiments/analog_model_comparison.csv")
    primary(comparison)
    sensitivity(comparison)
    retrieval()


if __name__ == "__main__":
    main()
