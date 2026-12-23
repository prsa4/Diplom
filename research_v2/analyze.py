import hashlib
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from data_pipeline import PROCESSED, RESULTS, ROOT, PARTS

FOCUS = ("CatBoost", "GNN", "Hybrid")
COLORS = {"CatBoost": "#176477", "GNN": "#8264a5", "Hybrid": "#b45d30"}


def save(fig, name):
    fig.savefig(RESULTS / f"{name}.png", dpi=170)
    plt.close(fig)


def analysis():
    metrics = pd.read_csv(RESULTS / "aqsoldb_metrics.csv")
    fields = ["mae", "rmse", "r2", "coverage", "interval_width"]
    grouped = metrics.groupby(["split", "model"])[fields]
    aggregates = grouped.agg(["mean", "std"])
    aggregates.columns = ["_".join(column) for column in aggregates.columns]
    aggregates.join(grouped.size().rename("runs")).to_csv(RESULTS / "summary.csv")
    focus = metrics[metrics.model.isin(FOCUS)]
    comparison = focus.pivot(index=["split", "seed"], columns="model", values="rmse")
    for competitor in ("CatBoost", "GNN"):
        if {"Hybrid", competitor}.issubset(comparison.columns):
            comparison[f"Hybrid minus {competitor}"] = comparison.Hybrid - comparison[competitor]
    comparison.to_csv(RESULTS / "paired_rmse.csv")
    fig, ax = plt.subplots(figsize=(7.3, 4.1), layout="constrained")
    for i, model in enumerate(FOCUS):
        rows = aggregates.xs(model, level="model") if model in metrics.model.values else None
        if rows is not None:
            rows = rows.reindex(["random", "scaffold"])
            ax.bar(np.arange(2) + (i - 1) * 0.23, rows.rmse_mean, 0.22,
                   yerr=rows.rmse_std.fillna(0), color=COLORS[model], label=model, capsize=4)
    ax.set(xticks=range(2), xticklabels=["Случайное", "По каркасам"], ylabel="RMSE, logS")
    ax.legend(ncol=3, loc="upper left")
    ax.grid(axis="y", alpha=0.2)
    save(fig, "model_comparison")

    table = pd.read_csv(PROCESSED / "aqsoldb.csv")
    features = ["MolWt", "TPSA", "MolLogP", "fr_Al_OH", "fr_Ar_OH", "fr_COO",
                "fr_amide", "fr_ester", "fr_nitrile", "fr_halogen"]
    provenance = pd.read_csv(ROOT / "data/raw/aqsoldb.csv")[["ID", "Group", "SD", "Ocurrences"]]
    table = table.merge(provenance, left_on="source_id", right_on="ID", validate="many_to_one")
    overall, errors, stereo_rows, manifests = [], [], [], []
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    for n, method in enumerate(("random", "scaffold")):
        directory = ROOT / "weights" / "aqsoldb" / method / "42"
        shap = pd.read_csv(directory / "shap.csv")
        shap.to_csv(RESULTS / f"shap_{method}_42.csv", index=False)
        if method == "scaffold":
            shap_fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
            top = shap.head(12).iloc[::-1]
            ax.barh(top.feature, top.mean_abs_shap, color=COLORS["CatBoost"])
            ax.set_xlabel("Средний абсолютный вклад SHAP, logS")
            save(shap_fig, "shap_scaffold")
        for model in FOCUS:
            path = directory / f"{model}_predictions.csv"
            if not path.exists():
                continue
            subset = pd.read_csv(path).merge(table, on="canonical", validate="one_to_one")
            subset["residual"] = subset.predicted - subset.actual
            subset["error"] = subset.residual.abs()
            subset["similarity_bin"] = pd.cut(subset.train_similarity, [-0.001, .25, .5, .75, 1.0])
            subset["stereo"] = np.where(subset.stereo_defined > 0, "defined", "none_defined")
            prefix = {"split": method, "model": model, "seed": 42}
            for column in ["MolWt", "TPSA", "MolLogP", "train_similarity"]:
                rho = spearmanr(subset[column], subset.error, nan_policy="omit").statistic
                overall.append(prefix | {"variable": column, "group": "spearman",
                                         "n": len(subset), "value": rho})
            for column in ["similarity_bin", "Group", "stereo"]:
                for key, values in subset.groupby(column, observed=True):
                    overall.append(prefix | {"variable": column, "group": str(key),
                                             "n": len(values), "value": values.error.mean()})
            for column in features[3:]:
                for key, values in subset.groupby(subset[column] > 0):
                    overall.append(prefix | {"variable": column, "group": str(key),
                                             "n": len(values), "value": values.error.mean()})
            multi = subset[subset.Ocurrences > 1]
            if len(multi) > 1:
                overall.append(prefix | {"variable": "SD", "group": "spearman",
                                         "n": len(multi), "value": spearmanr(multi.SD, multi.error).statistic})
            fields = ["canonical", "source_id", "actual", "predicted", "error", "train_similarity",
                      "Group", "components", "charge", "MolWt", "MolLogP", "TPSA"]
            errors.extend(subset.nlargest(10, "error")[fields].assign(**prefix).to_dict("records"))
            from itertools import combinations
            for key, rows in subset.groupby("connectivity"):
                for left, right in combinations(rows.itertuples(), 2):
                    if left.stereo_defined <= 0 or right.stereo_defined <= 0:
                        continue
                    stereo_rows.append(prefix | {"connectivity": key, "left": left.canonical,
                                                 "right": right.canonical,
                                                 "observed_gap": abs(left.actual - right.actual),
                                                 "predicted_gap": abs(left.predicted - right.predicted)})
            if model == "CatBoost":
                axes[n, 0].scatter(subset.actual, subset.predicted, s=7, alpha=.4, c=COLORS[model])
                low, high = subset.actual.min(), subset.actual.max()
                axes[n, 0].plot([low, high], [low, high], c="#606060", lw=1)
                axes[n, 0].set(xlabel="Измеренный logS", ylabel="Прогноз logS", title=method)
            axes[n, 1].hist(subset.residual, bins=np.linspace(-7, 7, 55), histtype="step",
                            label=model, color=COLORS[model])
        axes[n, 1].set(xlabel="Прогноз − наблюдение", ylabel="Число структур", title=method)
        axes[n, 1].legend()
    save(fig, "parity_errors")
    for split in ("random", "scaffold"):
        for directory in sorted((ROOT / "weights" / "aqsoldb" / split).iterdir()):
            manifest = directory / "split.csv"
            sizes = pd.read_csv(manifest).partition.value_counts()
            manifests.append({"split": split, "seed": int(directory.name),
                              "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                              **{part: int(sizes[part]) for part in PARTS}})
            for model in ("GNN", "Hybrid"):
                for suffix in ("history.csv", "device.json"):
                    path = directory / f"{model}_{suffix}"
                    if path.exists():
                        shutil.copyfile(path, RESULTS / f"{split}_{directory.name}_{path.name}")
    pd.DataFrame(manifests).to_csv(RESULTS / "split_manifest_hashes.csv", index=False)
    for data, filename in [(overall, "error_groups"), (errors, "largest_errors"), (stereo_rows, "stereo_pairs")]:
        pd.DataFrame(data).to_csv(RESULTS / f"{filename}.csv", index=False)
    print(aggregates[["mae_mean", "rmse_mean", "r2_mean", "coverage_mean"]].round(3))


if __name__ == "__main__":
    analysis()
