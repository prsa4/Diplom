import hashlib
import json
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

from chemistry import fingerprint, parse, similarities
from data_pipeline import KEYS, PROCESSED, RAW, ROOT
from evaluate_bigsol_panel import (OUTPUT as ORIGINAL, SOURCE, build_panel, keyed_structures,
                                   panel_predictions, read_source)
from training import evaluate

OUT = ROOT / "experiments/bigsol_validation"
MODELS = ("CatBoost", "LightGBM", "GNN", "Hybrid", "Consensus")
KEYS4 = KEYS[:-1]
RNG_SEED = 20261212
BOOTSTRAPS = 10000


def audit_panel(rows, rebuilt, pred):
    observed = pd.read_csv(ORIGINAL / "measurements.csv")
    assert observed.source_row.is_unique and rows.source_row.is_unique
    restored = rows[observed.columns].reset_index(drop=True).replace("", np.nan)
    pd.testing.assert_frame_equal(restored, observed, check_dtype=False)
    assert rows.SMILES_Solvent.eq("O").all() and rows.Temperature_K.between(297.65, 298.65).all()
    assert rows.Temperature_K.notna().all() and rows["Solubility(mole_fraction)"].between(0, .01, inclusive="right").all()
    assert np.isfinite(rows.actual).all() and rows["Solubility(mol/L)"].gt(0).all()
    assert not rows.duplicated(["canonical", "Source", "Temperature_K", "solid_form_label", "actual"]).any()
    density_path = SOURCE / "BigSolDBv2.2_densities.csv"
    assert hashlib.md5(density_path.read_bytes()).hexdigest() == "059ae2deadb2ad1523fd4e24b2c88133"
    density = pd.read_csv(density_path)
    water = density[density.Solvent.str.casefold().eq("water")].sort_values("Temperature_K")
    expected_density = np.interp(rows.Temperature_K, water.Temperature_K, pd.to_numeric(water["Density_g/cm^3"]))
    fraction = rows["Solubility(mole_fraction)"]
    expected = np.log10(fraction / (1 - fraction) * 1000 * expected_density / 18.01528)
    unit_check = rows[["source_row", "Source", "Temperature_K", "actual"]].assign(
        mole_fraction=fraction, expected_density=expected_density, recomputed_logS=expected,
        delta=rows.actual - expected)
    unit_check.to_csv(OUT / "unit_check.csv", index=False)
    assert unit_check.delta.abs().max() < .001

    overlaps = []
    weights = ROOT / "weights/aqsoldb"
    for path in sorted(weights.glob("*/*/split.csv")):
        manifest = pd.read_csv(path)
        for partition, frame in manifest.groupby("partition"):
            result = {key: len(set(rows[key].dropna()) & set(frame[key].dropna()) - {""}) for key in KEYS4}
            overlaps.append(dict(split=path.parent.parent.name, seed=int(path.parent.name),
                                 partition=partition, **result))
            assert not any(result.values()), (path, partition, result)
    pd.DataFrame(overlaps).to_csv(OUT / "structural_overlap.csv", index=False)

    assert len(pred) == 502 and not pred.duplicated(["split", "canonical"]).any()
    assert np.isfinite(pred[[f"{name}_prediction" for name in MODELS]].to_numpy()).all()
    for split, frame in pred.groupby("split"):
        expected_targets = rebuilt.set_index("canonical").actual.reindex(frame.canonical)
        assert np.allclose(expected_targets, frame.actual, atol=1e-10, rtol=0)
        manifest = pd.read_csv(weights / split / "42/split.csv")
        known = manifest.loc[manifest.partition.eq("train"), "scaffold"].dropna()
        novel = frame.scaffold.notna() & ~frame.scaffold.isin(known)
        assert frame.novel_scaffold.eq(novel).all()
        average = frame[[f"{name}_prediction" for name in ("CatBoost", "LightGBM", "Hybrid")]].mean(axis=1)
        assert np.allclose(frame.Consensus_prediction, average, atol=1e-6, rtol=0)
    aq = PROCESSED / "aqsoldb.csv"
    aq_hash = hashlib.sha256(aq.read_bytes()).hexdigest()
    receipts = [json.loads(p.read_text(encoding="utf-8"))
                for p in (ROOT / "experiments").glob("aqsoldb_*_run.json")]
    assert receipts and all(r["config"]["dataset"] == "aqsoldb" and r["processed_sha256"] == aq_hash
                            for r in receipts)
    return dict(measurements=len(rows), compounds=rows.canonical.nunique(),
                source_publications=rows.Source.nunique(), min_temperature_K=rows.Temperature_K.min(),
                max_temperature_K=rows.Temperature_K.max(),
                max_log10_error=float((np.log10(rows["Solubility(mol/L)"]) - rows.actual).abs().max()),
                max_density_conversion_difference=float(unit_check.delta.abs().max()),
                maximum_mole_fraction=float(fraction.max()), original_receipts=len(receipts))


def publication_clusters(frame, measurements):
    parent = {m: m for m in frame.canonical}

    def root(m):
        while parent[m] != m:
            m = parent[m]
        return m

    subset = measurements[measurements.canonical.isin(parent)]
    for _, group in subset.groupby("Source"):
        leader = group.canonical.iloc[0]
        for m in group.canonical.unique():
            parent[root(m)] = root(leader)
    return frame.canonical.map(root)


def bootstrap(squared, keys, rng):
    grouped = pd.DataFrame(squared, columns=MODELS).groupby(keys.to_numpy())
    counts = grouped.size().to_numpy()
    sums = grouped.sum().to_numpy()
    weights = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=BOOTSTRAPS)
    rmses = np.sqrt((weights @ sums) / (weights @ counts)[:, None])
    return rmses, len(counts)


def score_panel(pred, measurements):
    old = pd.read_csv(ORIGINAL / "metrics.csv").set_index(["split", "cohort", "model"])
    metrics, comparisons = [], []
    rng = np.random.default_rng(RNG_SEED)
    for split, group in pred.groupby("split"):
        for cohort, frame in (("all", group), ("novel_scaffold", group[group.novel_scaffold]),
                              ("phase_checked", group[group.phase_checked])):
            residuals = np.column_stack([frame[f"{name}_prediction"] - frame.actual for name in MODELS])
            squared = residuals ** 2
            point = np.sqrt(squared.mean(axis=0))
            for name in MODELS:
                record = evaluate(frame.actual, frame[f"{name}_prediction"])
                ref = old.loc[(split, cohort, name)]
                assert len(frame) == ref.n and all(np.isclose(v, ref[k], atol=2e-8, rtol=0)
                                                   for k, v in record.items()), (split, cohort, name)
                metrics.append(dict(split=split, cohort=cohort, model=name, n=len(frame), **record))
            for unit, keys in (("molecule", frame.canonical), ("publication_cluster", publication_clusters(frame, measurements))):
                samples, clusters = bootstrap(squared, keys, rng)
                for a, b in combinations(range(len(MODELS)), 2):
                    delta = samples[:, a] - samples[:, b]
                    low, high = np.quantile(delta, [.025, .975])
                    wide_low, wide_high = np.quantile(delta, [.0025, .9975])
                    comparisons.append(dict(split=split, cohort=cohort, unit=unit, resampling_units=clusters,
                                            n=len(frame), left=MODELS[a], right=MODELS[b],
                                            delta_rmse=point[a] - point[b], ci95_low=low, ci95_high=high,
                                            ci995_low=wide_low, ci995_high=wide_high))
    pd.DataFrame(metrics).to_csv(OUT / "metrics_verified.csv", index=False)
    return pd.DataFrame(comparisons)


def pairs_from_measurements(rows, same_temperature, min_gap=1., max_gap=np.inf):
    group_columns = ["Source", "method"] + (["Temperature_K"] if same_temperature else [])
    usable = rows.groupby(group_columns + ["canonical"], as_index=False).agg(
        actual=("actual", "median"), temp_min=("Temperature_K", "min"), temp_max=("Temperature_K", "max"),
        measurement_ids=("source_row", lambda ids: "|".join(map(str, sorted(ids)))))
    bits = {value: fingerprint(parse(value)) for value in usable.canonical.unique()}
    records = []
    for _, group in usable.groupby(group_columns):
        for a, b in combinations(group.itertuples(), 2):
            similarity = similarities(bits[a.canonical], [bits[b.canonical]])[0]
            gap = b.actual - a.actual
            if similarity >= .4 and min_gap <= abs(gap) < max_gap:
                records.append(dict(source=a.Source, method=a.method, left=a.canonical, right=b.canonical,
                                    measured_left=a.actual, measured_right=b.actual, measured_gap=gap,
                                    similarity=similarity, left_temp_min=a.temp_min, left_temp_max=a.temp_max,
                                    right_temp_min=b.temp_min, right_temp_max=b.temp_max,
                                    left_source_rows=a.measurement_ids, right_source_rows=b.measurement_ids))
    return pd.DataFrame(records, columns=["source", "method", "left", "right", "measured_left",
                                         "measured_right", "measured_gap", "similarity", "left_temp_min",
                                         "left_temp_max", "right_temp_min", "right_temp_max",
                                         "left_source_rows", "right_source_rows"])


def score_pairs(pairs, predictions):
    pairs = pairs.copy()
    pairs["observed_more_soluble"] = np.where(pairs.measured_gap.gt(0), "right", "left")
    summary = []
    for split, frame in predictions.groupby("split"):
        frame = frame.set_index("canonical")
        for model in MODELS:
            name = model + "_prediction"
            delta = frame.loc[pairs.right, name].to_numpy() - frame.loc[pairs.left, name].to_numpy()
            correct = np.sign(delta) == np.sign(pairs.measured_gap)
            pairs[f"{split}_{model}_gap"] = delta
            pairs[f"{split}_{model}_correct"] = correct
            summary.append(dict(split=split, model=model, n=len(pairs), correct=int(correct.sum()),
                                accuracy=float(correct.mean()), publications=pairs.source.nunique(),
                                molecules=len(set(pairs.left) | set(pairs.right))))
    return pairs, pd.DataFrame(summary)


def rank_candidate_lists(pairs, predictions):
    forward = pairs.assign(query=pairs.left, candidate=pairs.right, gain=pairs.measured_gap)
    backward = pairs.assign(query=pairs.right, candidate=pairs.left, gain=-pairs.measured_gap)
    directed = pd.concat([forward, backward])
    records = []
    for split, estimates in predictions.groupby("split"):
        estimates = estimates.set_index("canonical")
        for (doi, temperature, query), pool in directed.groupby(["source", "left_temp_min", "query"]):
            scores = {"Tanimoto": pool.similarity.to_numpy()}
            scores.update({name: estimates.loc[pool.candidate, f"{name}_prediction"].to_numpy() for name in MODELS})
            observed = pool.gain.to_numpy()
            for name, score in scores.items():
                order = np.argsort(-score, kind="stable")[:5]
                records.append(dict(split=split, source=doi, temperature_K=temperature, query=query,
                                    ranking=name, candidates=len(pool), has_improvement=bool((observed >= 1).any()),
                                    first_gain=float(observed[order[0]]),
                                    hit_at_1=bool(observed[order[0]] >= 1), hit_at_5=bool((observed[order] >= 1).any())))
    detail = pd.DataFrame(records)
    return detail, (detail.groupby(["split", "ranking"], as_index=False)
                    .agg(n=("query", "size"), possible=("has_improvement", "sum"),
                         hits_at_1=("hit_at_1", "sum"), hits_at_5=("hit_at_5", "sum")))


def independent_pairs(original):
    raw = read_source("BigSolDBv2.2.csv").reset_index(names="source_row")
    raw = raw.loc[raw.SMILES_Solvent.eq("O") & raw.Temperature_K.between(293.15, 303.15)
                  & raw["Solubility(mole_fraction)"].between(0, .01, inclusive="right")
                  & np.isfinite(raw["LogS(mol/L)"]) & ~raw.Source.isin(original.Source)].copy()
    methods = read_source("BigSolDBv2.2_methods.csv").rename(columns={"doi": "Source"})
    methods = methods.loc[methods.solubility_type.eq("equilibrium") &
                          methods.temperature_control.eq("thermostated") &
                          ~methods.method.isin(["not_reported", "other"]) & methods.method.notna()]
    raw = raw.merge(methods[["Source", "method"]], on="Source", validate="many_to_one")
    keys = keyed_structures(raw.SMILES_Solute)
    raw = raw.merge(keys, left_on="SMILES_Solute", right_on="SMILES", validate="many_to_one")
    raw = raw.loc[raw.neutral_single_organic & raw.inchi_connectivity.ne("")]
    phase = read_source("BigSolDBv2.2_solid_forms.csv").rename(columns={"doi": "Source"})
    form_keys = ["Source", "SMILES_Solute", "solid_form_label"]
    phase = phase[form_keys + ["solid_form", "phase_change_observed", "solid_phase_control"]].drop_duplicates()
    phase = phase.loc[~phase.duplicated(form_keys, keep=False)]
    raw = raw.merge(phase, on=form_keys, how="left", validate="many_to_one")
    raw = raw.loc[~raw.solid_form.isin(["salt", "hydrate", "solvate"]) &
                  raw.phase_change_observed.isin(["none", "not_checked"])]
    forms_per_group = raw.groupby(["Source", "Temperature_K", "canonical"]).solid_form_label.transform(
        lambda values: values.nunique(dropna=False))
    raw = raw.loc[forms_per_group.eq(1)]
    curated = pd.read_csv(ROOT / "data/source_audit/OChemCurated.csv", dtype={"CASRN": str})
    aq_meta = pd.read_csv(ROOT / "data/source_audit/AqSolDB_Enriched_for_AqSolDBc.csv", dtype={"CAS": str})
    refs = (original, pd.read_csv(PROCESSED / "aqsoldb.csv"), pd.read_csv(PROCESSED / "esol.csv"),
            keyed_structures(curated.SMILES), keyed_structures(pd.read_csv(RAW / "ochem_unseen.csv").SMILES))
    for key in KEYS4:
        seen = set().union(*(set(ref[key].dropna()) for ref in refs))
        raw = raw.loc[~raw[key].isin(seen - {""})]
    cas = set(original.CAS.dropna()) | set(aq_meta.CAS.dropna()) | set(curated.CASRN.dropna())
    raw = raw.loc[~raw.CAS.isin(cas)].rename(columns={"LogS(mol/L)": "actual"})
    single = raw.groupby("inchi_connectivity").canonical.transform("nunique").eq(1)
    raw = raw.loc[single]
    pairs = pairs_from_measurements(raw, same_temperature=True)
    if not pairs.empty:
        pairs["distance_to_25c"] = (pairs.left_temp_min - 298.15).abs()
        pairs = (pairs.sort_values(["distance_to_25c", "left_temp_min", "source"])
                 .drop_duplicates(["left", "right"]).drop(columns="distance_to_25c"))
    return raw, pairs


def main():
    torch.set_num_threads(4)
    RDLogger.DisableLog("rdApp.warning")
    RDLogger.DisableLog("rdApp.error")
    OUT.mkdir(parents=True, exist_ok=True)
    measurements, rebuilt, _ = build_panel()
    pred = pd.read_csv(ORIGINAL / "predictions.csv")
    audit = audit_panel(measurements, rebuilt, pred)
    differences = score_panel(pred, measurements)
    differences.to_csv(OUT / "paired_bootstrap.csv", index=False)
    original_pairs = pairs_from_measurements(measurements, same_temperature=False)
    stored = pd.read_csv(ORIGINAL / "same_publication_analog_pairs.csv")
    pd.testing.assert_frame_equal(original_pairs[["source", "left", "right", "similarity", "measured_gap"]],
                                  stored[["source", "left", "right", "similarity", "measured_gap"]],
                                  check_dtype=False)
    pairs, accuracy = score_pairs(original_pairs, pred)
    temperature_columns = ["left_temp_min", "left_temp_max", "right_temp_min", "right_temp_max"]
    pairs["same_reported_temperature"] = np.isclose(pairs[temperature_columns].max(axis=1),
                                                     pairs[temperature_columns].min(axis=1), rtol=0, atol=1e-8)
    pairs.to_csv(OUT / "original_analog_pairs.csv", index=False)
    accuracy.to_csv(OUT / "original_analog_accuracy.csv", index=False)
    appearances = pd.concat([pairs.left, pairs.right]).value_counts()
    appearances.rename_axis("canonical").rename("pairs").to_csv(OUT / "original_analog_reuse.csv")

    forms = measurements.groupby(["Source", "Temperature_K", "canonical"]).solid_form_label.transform(
        lambda values: values.nunique(dropna=False))
    comparable = pairs_from_measurements(measurements[forms.eq(1)], same_temperature=True, min_gap=0.)
    small = comparable.loc[comparable.measured_gap.abs().between(0, 1, inclusive="neither")]
    small_pairs, small_accuracy = score_pairs(small, pred)
    small_pairs.to_csv(OUT / "small_gap_analog_pairs.csv", index=False)
    small_accuracy.to_csv(OUT / "small_gap_analog_accuracy.csv", index=False)
    candidate_lists, ranking_summary = rank_candidate_lists(comparable, pred)
    candidate_lists.to_csv(OUT / "retrieval_queries.csv", index=False)
    ranking_summary.to_csv(OUT / "retrieval_summary.csv", index=False)

    extra_rows, extra_pairs = independent_pairs(measurements)
    if not extra_pairs.empty:
        compounds = set(extra_pairs.left) | set(extra_pairs.right)
        frame = extra_rows.loc[extra_rows.canonical.isin(compounds),
                               ["canonical", "actual", "scaffold"]].drop_duplicates("canonical")
        frame["phase_checked"] = False
        new_predictions = pd.concat([panel_predictions(frame, split)[0] for split in ("random", "scaffold")])
        extra_pairs, extra_accuracy = score_pairs(extra_pairs, new_predictions)
        extra_accuracy.to_csv(OUT / "additional_analog_accuracy.csv", index=False)
    extra_pairs.to_csv(OUT / "additional_analog_pairs.csv", index=False)
    audit |= dict(bootstrap_draws=BOOTSTRAPS, bootstrap_seed=RNG_SEED,
                  original_pairs=len(pairs), original_pair_compounds=len(appearances),
                  original_compounds_reused=int((appearances > 1).sum()),
                  original_same_temperature=int(pairs.same_reported_temperature.sum()),
                  small_gap_pairs=len(small_pairs),
                  additional_candidates=len(extra_rows), additional_pairs=len(extra_pairs),
                  additional_publications=int(extra_pairs.source.nunique()) if not extra_pairs.empty else 0)
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
