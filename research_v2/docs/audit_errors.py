import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors3D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chemistry import DESCRIPTORS, descriptors, identity, parse
from data_pipeline import KEYS, read_source
from external_validation import load_external, screen

OUT = ROOT / "docs/figures/error_analysis"
ART = ROOT / "weights"
MODELS = ["CatBoost", "LightGBM", "GNN", "Hybrid"]
SEEDS = (42, 137, 2026)
MIN_GROUP = 30
BINS = {
    "actual": [-np.inf, -6, -4, -2, 0, np.inf],
    "MolWt": [-np.inf, 150, 250, 400, 600, np.inf],
    "MolLogP": [-np.inf, 0, 2, 4, 6, np.inf],
    "TPSA": [-np.inf, 40, 80, 120, np.inf],
    "NumHDonors": [-np.inf, 0, 1, 2, np.inf],
    "NumHAcceptors": [-np.inf, 1, 3, 5, np.inf],
    "NumRotatableBonds": [-np.inf, 1, 4, 8, np.inf],
    "similarity": [-np.inf, .25, .4, .55, .7, np.inf],
    "SD": [-np.inf, 0, .1, .5, np.inf],
}
PRESENCE = ("fr_Al_OH", "fr_Ar_OH", "fr_COO", "fr_amide", "fr_ester", "fr_halogen")
STEREO = ["None detected", "Fully specified", "Unspecified present"]
COLORS = ["#05766c", "#255cb0", "#ac4e18", "#913c78"]


def save(table, name):
    table.to_csv(OUT / (name + ".csv"), index=False, float_format="%.8g")


def stereo(mol):
    elements = list(Chem.FindPotentialStereo(mol))
    if not elements:
        return STEREO[0]
    return STEREO[1] if all(e.specified == Chem.StereoSpecified.Specified for e in elements) else STEREO[2]


def partitions(manifest, split):
    assert manifest.canonical.is_unique
    counts = manifest.partition.value_counts().to_dict()
    assert counts == {"train": 6759, "validation": 966, "calibration": 965, "test": 965}, counts
    for key in KEYS if split == "scaffold" else KEYS[:-1]:
        rows = manifest if key == "scaffold" else manifest.loc[manifest[key].ne("")]
        assert rows.groupby(key).partition.nunique().max() == 1, key
    return counts


def combine(base, directory, split, external=False):
    key = "row" if external else "canonical"
    result = base.copy()
    for model in MODELS:
        path = directory / (f"ochem_{split}_{model}_predictions.csv" if external else f"{model}_predictions.csv")
        prediction = pd.read_csv(path).rename(columns={
            "prediction": model, "predicted": model, "train_similarity": "similarity",
            "nearest_train": "similarity", "actual": "recorded_actual",
        })
        assert set(result[key]) == set(prediction[key]), path
        columns = [key, model, "similarity", "lower", "upper"]
        if not external:
            columns.append("recorded_actual")
        result = result.merge(prediction[columns], on=key, validate="one_to_one", suffixes=("", "_check"))
        if not external:
            assert np.allclose(result.actual, result.pop("recorded_actual"), rtol=0, atol=1e-8), path
        if "similarity_check" in result:
            assert np.allclose(result.similarity, result.pop("similarity_check"), rtol=0, atol=1e-12), path
        result[f"{model}_covered"] = (result.actual - result[model]).abs() <= (
            (result.pop("upper") - result.pop("lower")) / 2 + 1e-12)
    assert np.isfinite(result[MODELS + ["actual", "similarity"]]).all().all()
    return result


def statistics(frame):
    error = frame[MODELS].sub(frame.actual, axis=0)
    for model in MODELS:
        signed = error[model]
        absolute = signed.abs()
        yield dict(model=model, n=len(frame), bias=signed.mean(), mae=absolute.mean(),
                   rmse=np.sqrt(signed.pow(2).mean()), median_ae=absolute.median(),
                   p90_ae=absolute.quantile(.9), pct_ae_gt2=100 * absolute.gt(2).mean(),
                   coverage=frame[f"{model}_covered"].mean(),
                   r2=1 - signed.pow(2).sum() / frame.actual.sub(frame.actual.mean()).pow(2).sum()
                   if frame.actual.nunique() > 1 else np.nan)


def rank_associations(frame):
    features = ["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
                "NumRotatableBonds", "HeavyAtomCount", "similarity"]
    ranks = frame[features].rank()
    for model in MODELS:
        errors = (frame[model] - frame.actual).abs()
        yield dict(model=model, **ranks.corrwith(errors.rank()).to_dict())


def categories(frame):
    labels = {key: pd.cut(frame[key], bounds) for key, bounds in BINS.items() if key in frame}
    for key in (*PRESENCE, "charge", "components"):
        if key in frame:
            threshold = 1 if key == "components" else 0
            labels[key] = frame[key].ne(0) if key == "charge" else frame[key].gt(threshold)
    for key in ("stereo", "source", "Group", "novel_scaffold"):
        if key in frame:
            labels[key] = frame[key]
    if "Ocurrences" in frame:
        labels["repeat_sd"] = pd.Series(np.select(
            [frame.Ocurrences.eq(1), frame.SD.gt(.5)], ["single", "repeat SD >0.5"],
            default="repeat SD <=0.5"), index=frame.index)
    return labels


def slices(frame):
    for feature, labels in categories(frame).items():
        for label, rows in frame.groupby(labels, observed=True):
            cohort = dict(feature=feature, group=str(label), n=len(rows))
            yield cohort
            if len(rows) >= MIN_GROUP:
                for stats in statistics(rows):
                    yield cohort | stats | {"median_mw": rows.MolWt.median(),
                                           "median_logp": rows.MolLogP.median(),
                                           "median_logs": rows.actual.median()}


def stratified_difference(left, right, feature, split_ends):
    def cells(frame):
        labels = [pd.cut(frame[key], breaks, labels=False) for key, breaks in split_ends.items()]
        return dict(tuple(frame.groupby(labels)))

    left_cells, right_cells = cells(left), cells(right)
    usable = [(a, right_cells[key]) for key, a in left_cells.items()
              if key in right_cells and min(len(a), len(right_cells[key])) >= 5]
    weights = [min(len(a), len(b)) for a, b in usable]
    if not usable:
        return []
    return [
        dict(contrast=feature, model=model, left_total=len(left), right_total=len(right),
             cells=len(usable), left_n=sum(len(a) for a, _ in usable), right_n=sum(len(b) for _, b in usable),
             overlap_weight=sum(weights), right_minus_left_mae=np.average(
                 [(b[model] - b.actual).abs().mean() - (a[model] - a.actual).abs().mean()
                  for a, b in usable], weights=weights))
        for model in MODELS
    ]


def plot_results(frames, reports):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.8), sharex=True, sharey=True, layout="constrained")
    for row, name in enumerate(("AqSolDB", "OChemUnseen")):
        frame = frames[name, "scaffold", 42]
        for ax, model, color in zip(axes[row], MODELS, COLORS):
            ax.scatter(frame.actual, frame[model] - frame.actual, s=6, alpha=.28, color=color, linewidths=0)
            ax.axhline(0, color="black", linewidth=.7)
            ax.set_title(f"{model} · n={len(frame):,}")
    for ax, name in zip(axes[:, 0], ("AqSolDB", "OChemUnseen")):
        ax.set_ylabel(f"{name}\nПрогноз − измерение (logS)")
    fig.supxlabel("Измеренное logS")
    fig.suptitle("Остатки моделей на двух выборках · scaffold, seed 42")
    fig.savefig(OUT / "residuals.png", dpi=170)
    plt.close(fig)

    chosen = ("actual", "similarity", "MolWt", "MolLogP", "TPSA", "stereo")
    titles = ("Измеренное logS", "Макс. Танимото с train", "Молекулярная масса",
              "RDKit MolLogP", "TPSA, Å²", "Стереохимия")
    stereo_labels = dict(zip(STEREO, ("Нет", "Полная", "Неполная")))
    for name in ("AqSolDB", "OChemUnseen"):
        report = reports.query("dataset == @name and split == 'scaffold' and seed == 42")
        fig, axes = plt.subplots(2, 3, figsize=(14, 7.3), layout="constrained")
        for ax, feature, title in zip(axes.flat, chosen, titles):
            data = report[report.feature.eq(feature)]
            counts = data[data.model.isna()]
            groups = counts.group.tolist()
            x = np.arange(len(groups))
            for model, color in zip(MODELS, COLORS):
                by_group = data[data.model.eq(model)].set_index("group").mae
                ax.plot(x, by_group.reindex(groups), color=color, marker="o", label=model, linewidth=1.5)
            ax.set_xticks(x, [f"{stereo_labels.get(g, g)}\nn={n}" for g, n in zip(groups, counts.n)], fontsize=8)
            ax.set_title(title)
            ax.set_ylabel("MAE, logS")
            ax.grid(axis="y", alpha=.2)
            ax.set_ylim(bottom=0)
        axes.flat[0].legend(fontsize=8, loc="best")
        fig.suptitle(f"{name} · scaffold, seed 42 · MAE показана при n ≥ {MIN_GROUP}")
        fig.savefig(OUT / f"groups_{name.lower()}.png", dpi=170)
        plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 6.8), sharex=True, sharey=True, layout="constrained")
    for ax, (split, seed) in zip(axes.flat, ((s, n) for s in ("random", "scaffold") for n in SEEDS)):
        for model, color in zip(MODELS[2:], COLORS[2:]):
            history = pd.read_csv(ART / "aqsoldb" / split / str(seed) / f"{model}_history.csv")
            ax.plot(history.epoch, history.validation_rmse, color=color, label=f"{model} validation")
            ax.plot(history.epoch, history.train_rmse, color=color, ls="--", alpha=.65, label=f"{model} train")
        ax.set_title(f"{split} · {seed}")
    axes.flat[0].legend(fontsize=8)
    fig.supxlabel("Эпоха")
    fig.supylabel("RMSE, logS")
    fig.savefig(OUT / "learning_curves.png", dpi=170)
    plt.close(fig)


def main():
    RDLogger.DisableLog("rdApp.warning")
    RDLogger.DisableLog("rdApp.error")
    OUT.mkdir(parents=True, exist_ok=True)
    processed = ROOT / "data/processed"
    aq = pd.read_csv(processed / "aqsoldb.csv").fillna({key: "" for key in KEYS})
    esol = pd.read_csv(processed / "esol.csv").fillna({key: "" for key in KEYS})
    raw_aq = read_source("aqsoldb")
    read_source("esol")
    raw_oc = load_external(ROOT / "data/raw/ochem_unseen.csv")
    external, screened = screen(raw_oc, {"aqsoldb": aq, "esol": esol})
    recheck = ART / "recheck"
    original_external = pd.read_csv(recheck / "ochem_external_manifest.csv").fillna({key: "" for key in KEYS})
    pd.testing.assert_frame_equal(external, original_external[external.columns], check_exact=False)
    aq = aq.merge(raw_aq[["ID", "Name", "SD", "Ocurrences", "Group"]], left_on="source_id",
                  right_on="ID", validate="one_to_one")
    aq["source"] = aq.ID.str.split("-").str[0]
    aq["stereo"] = [stereo(parse(s)) for s in aq.original_smiles]
    ext_mols = [parse(s) for s in external.canonical]
    external[list(DESCRIPTORS)] = np.array([descriptors(mol) for mol in ext_mols])
    external["stereo"] = [stereo(mol) for mol in ext_mols]
    external["charge"] = [Chem.GetFormalCharge(mol) for mol in ext_mols]
    external["components"] = [len(Chem.GetMolFrags(mol)) for mol in ext_mols]
    external["ID"] = external.row.map(lambda row: f"OC:{row}")
    frames, all_stats, groups, examples, histories, split_audit, contrasts = {}, [], [], [], [], [], []
    associations = []
    internal_metrics = pd.read_csv(ROOT / "experiments/aqsoldb_metrics.csv")
    external_metrics = pd.read_csv(ROOT / "experiments/ochem_external_metrics.csv")
    for split in ("random", "scaffold"):
        for seed in SEEDS:
            directory = ART / "aqsoldb" / split / str(seed)
            manifest = pd.read_csv(directory / "split.csv").fillna({key: "" for key in KEYS})
            split_audit.append(dict(split=split, seed=seed, **partitions(manifest, split),
                                    acyclic_test=int((manifest.partition.eq("test") & manifest.scaffold.eq("")).sum())))
            base = aq[aq.canonical.isin(manifest.loc[manifest.partition.eq("test"), "canonical"])]
            frames["AqSolDB", split, seed] = combine(base.rename(columns={"logS": "actual"}), directory, split)
            if seed == 42:
                repeat = recheck / "weights/aqsoldb" / split / "42"
                for model in MODELS:
                    name = f"{model}_predictions.csv"
                    assert (directory / name).read_bytes() == (repeat / name).read_bytes(), name
                train = manifest.loc[manifest.partition.eq("train")]
                for key in KEYS[:-1]:
                    assert not (set(train[key]) & set(external[key]) - {""}), key
                external["novel_scaffold"] = external.scaffold.ne("") & ~external.scaffold.isin(train.scaffold)
                outside = combine(external.rename(columns={"logS": "actual"}), recheck, split, external=True)
                frames["OChemUnseen", split, seed] = outside
                novel = external_metrics.query("train_split == @split and external_group == 'unseen_nonempty_scaffold'")
                novel = novel.set_index("model")
                for stats in statistics(outside[outside.novel_scaffold]):
                    assert all(np.isclose(stats[k], novel.loc[stats["model"], k], atol=1e-7, rtol=0)
                               for k in ("n", "mae", "rmse", "r2", "coverage"))
            for model in MODELS[2:]:
                h = pd.read_csv(directory / f"{model}_history.csv")
                best = h.loc[h.validation_rmse.idxmin()]
                histories.append(dict(split=split, seed=seed, model=model, epochs=len(h), best_epoch=best.epoch,
                                      train_proxy_at_best=best.train_rmse, validation_at_best=best.validation_rmse,
                                      train_proxy_last=h.iloc[-1].train_rmse, validation_last=h.iloc[-1].validation_rmse))
    for (dataset, split, seed), frame in frames.items():
        cohort = dict(dataset=dataset, split=split, seed=seed)
        refs = (internal_metrics.query("split == @split and seed == @seed") if dataset == "AqSolDB"
                else external_metrics.query("train_split == @split and external_group == 'all'"))
        for stats in statistics(frame):
            ref = refs.set_index("model").loc[stats["model"]]
            assert all(np.isclose(stats[k], ref[k], atol=1e-7, rtol=0) for k in ("mae", "rmse", "r2", "coverage"))
            all_stats.append(cohort | stats)
            model = stats["model"]
            errors = frame[model] - frame.actual
            selected = frame.assign(prediction=frame[model], signed=errors, absolute=errors.abs()).nlargest(8, "absolute")
            examples.extend([cohort | {"model": model} | row for row in selected[
                ["ID", "canonical", "actual", "prediction", "signed", "similarity", "stereo", "MolWt"]
            ].to_dict("records")])
        groups.extend(cohort | row for row in slices(frame))
        associations.extend(cohort | row for row in rank_associations(frame))
        if split == "scaffold" and seed == 42:
            bounds = {"MolWt": [-np.inf, 250, np.inf], "MolLogP": [-np.inf, 3, np.inf],
                      "actual": [-np.inf, -4, -2, np.inf], "similarity": [-np.inf, .4, np.inf]}
            for label in STEREO[:2]:
                contrasts.extend(stratified_difference(frame[frame.stereo.eq(label)], frame[frame.stereo.eq(STEREO[2])],
                                                        f"{dataset}: unspecified minus {label}", bounds))
    contrasts.extend(stratified_difference(frames["AqSolDB", "scaffold", 42], frames["OChemUnseen", "scaffold", 42],
                                            "OChemUnseen minus AqSolDB", bounds))
    group_table = pd.DataFrame(groups)
    counts = group_table[group_table.model.isna()].dropna(axis=1, how="all")
    report = group_table[group_table.model.notna()]
    save(pd.DataFrame(all_stats), "metrics")
    save(report, "group_metrics")
    save(counts, "group_counts")
    save(pd.DataFrame(examples), "largest_errors")
    save(pd.DataFrame(histories), "learning_history")
    save(pd.DataFrame(split_audit), "split_audit")
    save(pd.DataFrame(contrasts), "stratified_mae")
    save(pd.DataFrame(associations), "spearman_abs_error")
    pair = report.pivot(index=["dataset", "split", "seed", "feature", "group", "n"], columns="model", values="mae")
    save(pair.assign(hybrid_minus_cat=pair.Hybrid - pair.CatBoost,
                     hybrid_minus_light=pair.Hybrid - pair.LightGBM,
                     hybrid_minus_gnn=pair.Hybrid - pair.GNN).reset_index(), "paired_group_mae")
    plot_results(frames, group_table)
    quality_audit(aq, esol, raw_aq, raw_oc, external, screened)


def quality_audit(aq, esol, raw_aq, raw_oc, external, screened):
    raw_external = []
    for row, (smiles, logs) in enumerate(raw_oc.itertuples(index=False, name=None)):
        try:
            mol = parse(smiles)
            keys = identity(mol)
        except (ValueError, RuntimeError):
            continue
        raw_external.append(dict(zip(KEYS, keys)) | {"row": row, "logS": logs, "stereo": stereo(mol)})
    oc = pd.DataFrame(raw_external)
    ex = external["row"]
    matches = oc.merge(aq[["canonical", "ID", "Name", "logS", "SD", "source"]], on="canonical",
                       suffixes=("_oc", "_aq"), validate="many_to_one")
    matches["delta"] = matches.logS_oc - matches.logS_aq
    save(matches.sort_values("delta", key=abs, ascending=False), "canonical_overlap_labels")
    sets = {"AqSolDB": aq, "AqSolDB carbon": aq[aq.has_carbon], "ESOL records": pd.read_csv(
        ROOT / "data/processed/esol_records.csv"), "OChem parsed": oc, "OChem retained": oc[oc.row.isin(ex)]}
    variants = []
    for name, table in sets.items():
        for key in KEYS[:-1]:
            grouped = table[table[key].fillna("").ne("")].groupby(key).logS.agg(["size", "min", "max"])
            repeated = grouped[grouped["size"].gt(1)].copy()
            repeated["spread"] = repeated["max"] - repeated["min"]
            variants.append(dict(dataset=name, key=key, groups=len(repeated), rows=repeated["size"].sum(),
                                 conflict_gt_1e_minus_8=repeated.spread.gt(1e-8).sum(),
                                 spread_ge1=repeated.spread.ge(1).sum(),
                                 largest_spread=repeated.spread.max()))
    save(pd.DataFrame(variants), "duplicate_groups")
    source_stats = aq.groupby("source").agg(n=("ID", "size"), logS_min=("logS", "min"),
                                          logS_median=("logS", "median"), logS_max=("logS", "max"),
                                          repeated=("Ocurrences", lambda x: x.gt(1).sum()))
    save(source_stats.reset_index(), "aqsoldb_sources")
    descriptions = {name: table.logS.describe(percentiles=[.01, .05, .5, .95, .99]).to_dict()
                    for name, table in sets.items()}
    overlap = {key: {name: int(oc[key].ne("").mul(oc[key].isin(table[key])).sum())
                     for name, table in {"AqSolDB": aq, "ESOL": esol}.items()} for key in KEYS[:-1]}
    counts = {name: table.stereo.value_counts().to_dict() for name, table in sets.items() if "stereo" in table}
    rejected = pd.read_csv(ROOT / "data/processed/aqsoldb_rejected.csv")
    summary = dict(stereo=counts, screened=screened, overlap_all_parsed=overlap,
                   aq_rejected=raw_aq.iloc[rejected.source_row][["ID", "Name", "SMILES"]].to_dict("records"),
                   exact_cross=dict(rows=len(matches), structures=matches.canonical.nunique(),
                                    delta_median=matches.delta.median(), abs_median=matches.delta.abs().median(),
                                    abs_p90=matches.delta.abs().quantile(.9), abs_ge1=int(matches.delta.abs().ge(1).sum()),
                                    abs_ge2=int(matches.delta.abs().ge(2).sum())),
                   descriptors_3d=[name for name, _ in Descriptors3D.descList],
                   logs=descriptions, repeated_sd=raw_aq.loc[raw_aq.Ocurrences.gt(1), "SD"].describe().to_dict())
    (OUT / "dataset_audit.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    ax.hist(matches.delta, bins=np.arange(-10, 10.25, .25), color="#255cb0", edgecolor="white", linewidth=.35)
    ax.axvline(0, color="black", lw=1)
    ax.set(title=f"Разность опубликованных logS для совпавших структур · n={len(matches)}",
           xlabel="OChemUnseen − AqSolDB, logS", ylabel="Число строк")
    fig.savefig(OUT / "cross_source_labels.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
