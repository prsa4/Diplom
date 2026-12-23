import hashlib
import json
from itertools import combinations

import joblib
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from chemistry import descriptors, fingerprint, parse, similarities
from data_pipeline import KEYS, PROCESSED, RAW, ROOT
from evaluate_bigsol_panel import OUTPUT as OLD_BIGSOL, keyed_structures
from inference import Predictor, consensus
from mlp_baseline import WEIGHTS, network, predict
from validate_bigsol import independent_pairs

DATA = ROOT / "data/analog_extended"
OUT = ROOT / "experiments"
PROTOCOL = OUT / "analog_extended_protocol.json"
KEYS4 = (*KEYS[:-1], "tautomer")
MODELS = ("CatBoost", "LightGBM", "GINE", "Hybrid", "MLP", "Ensemble")
AZ = "AstraZeneca equilibrium pH 7.4"
BIO = "Biogen kinetic pH 6.8"
BIGSOL = "BigSolDB new water series"
ENUMERATOR = rdMolStandardize.TautomerEnumerator()
ENUMERATOR.SetMaxTransforms(150)
UNCHARGER = rdMolStandardize.Uncharger()


def neutral_parent(smiles):
    parent = UNCHARGER.uncharge(rdMolStandardize.FragmentParent(parse(smiles)))
    Chem.RemoveStereochemistry(parent)
    return parent


def tautomer_key(smiles):
    return Chem.MolToSmiles(ENUMERATOR.Canonicalize(neutral_parent(smiles)), isomericSmiles=False)


def tautomer_index(prior, new):
    parents = {}
    for frame in (*new, *prior):
        for value in frame.canonical.dropna().unique():
            if value not in parents:
                mol = neutral_parent(value)
                parents[value] = (rdMolDescriptors.CalcMolFormula(mol), Chem.MolToSmiles(mol, isomericSmiles=False))
    buckets = {}
    active = {parents[s][0] for frame in new for s in frame.canonical.unique()}
    for formula, smiles in parents.values():
        if formula in active:
            buckets.setdefault(formula, set()).add(smiles)
    canonical, blocked = {}, set()
    for formula, group in buckets.items():
        if len(group) < 2:
            continue
        for smiles in sorted(group):
            try:
                result = ENUMERATOR.Enumerate(parse(smiles))
            except (ValueError, RuntimeError):
                blocked.add(formula)
                break
            if result.status != rdMolStandardize.TautomerEnumeratorStatus.Completed:
                blocked.add(formula)
                break
            canonical[smiles] = Chem.MolToSmiles(ENUMERATOR.PickCanonical(result), isomericSmiles=False)
    return {s: canonical.get(smiles, smiles) for s, (formula, smiles) in parents.items()
            if formula not in blocked}, len(blocked)


def filter_overlaps(frame, blocked):
    overlap = pd.Series(False, index=frame.index)
    for key, values in blocked.items():
        overlap |= frame[key].notna() & frame[key].ne("") & frame[key].isin(values)
    return frame.loc[~overlap].copy()


def collect_keys(references):
    return {key: set().union(*(set(frame[key].dropna()) for frame in references)) - {""}
            for key in KEYS4}


def load_assays():
    pages = [json.loads((DATA / name).read_text(encoding="utf-8-sig"))
             for name in ("az_0.json", "az_1000.json")]
    az = pd.DataFrame([row for page in pages for row in page["activities"]])
    assert len(az) == pages[0]["page_meta"]["total_count"] and az.activity_id.is_unique
    az_value = pd.to_numeric(az.standard_value, errors="coerce")
    valid_az = (az.assay_chembl_id.eq("CHEMBL3301364") & az.standard_type.eq("Solubility")
                & az.standard_units.eq("nM") & az_value.between(100, 1500000, inclusive="neither")
                & az.standard_relation.fillna("=").eq("=") & az.relation.fillna("=").eq("=")
                & az.data_validity_comment.isna())
    az = az.loc[valid_az].assign(raw_value=az_value[valid_az], actual=np.log10(az_value[valid_az]) - 9)
    az = az.rename(columns={"canonical_smiles": "SMILES", "activity_id": "record"})
    az = az.assign(panel=AZ, source="CHEMBL3301364", medium="aqueous buffer pH 7.4",
                   series="CHEMBL3301364", temperature_K=np.nan, raw_unit="nM")

    bio = pd.read_csv(DATA / "biogen.csv").rename(columns={"Internal ID": "record"})
    measured = pd.to_numeric(bio["LOG SOLUBILITY PH 6.8 (ug/mL)"], errors="coerce")
    n_bio_measured = int(np.isfinite(measured).sum())
    bio = bio.loc[np.isfinite(measured) & measured.ne(-1)].assign(raw_value=measured).copy()
    bio = bio.assign(panel=BIO, source="10.1021/acs.jcim.3c00160", medium="aqueous buffer pH 6.8, 2% DMSO",
                     series="Biogen solubility assay", temperature_K=np.nan, raw_unit="log10(ug/mL)")
    shared = ["record", "SMILES", "panel", "source", "medium", "series", "temperature_K", "raw_unit",
              "raw_value", "actual"]
    frames = []
    for raw in (az, bio):
        merged = raw.merge(keyed_structures(raw.SMILES), on="SMILES", validate="many_to_one")
        merged = merged.loc[merged.neutral_single_organic & merged.inchi_connectivity.ne("")].copy()
        if raw is bio:
            mw = merged.canonical.map(lambda s: Descriptors.MolWt(parse(s)))
            merged["actual"] = merged.raw_value - np.log10(mw) - 3
        frames.append(merged[shared + list(KEYS)])
    old = pd.read_csv(OLD_BIGSOL / "measurements.csv", dtype={"CAS": str})
    water, _ = independent_pairs(old)
    water = water.assign(
        panel=BIGSOL, source=water.Source, medium="water",
        series=water.Source + " | " + water.method + " | " + water.Temperature_K.astype(str),
        temperature_K=water.Temperature_K, record=water.source_row,
        raw_unit="log10(mol/L solvent)", raw_value=water.actual)
    frames.append(water[shared + list(KEYS)])
    return old, frames, {"AZ_deposited": pages[0]["page_meta"]["total_count"],
                         "AZ_interior_values": len(az), "Biogen_measured": n_bio_measured,
                         "Biogen_after_floor": len(bio)}


def prepare_panel():
    old, frames, audit = load_assays()
    curated = pd.read_csv(ROOT / "data/source_audit/OChemCurated.csv")
    prior = [old, pd.read_csv(PROCESSED / "aqsoldb.csv"), pd.read_csv(PROCESSED / "esol.csv"),
             keyed_structures(curated.SMILES), keyed_structures(pd.read_csv(RAW / "ochem_unseen.csv").SMILES)]
    tautomer, incomplete = tautomer_index(prior, frames)
    blocked = collect_keys([frame.assign(tautomer=frame.canonical.map(tautomer)) for frame in prior])
    cleaned = [filter_overlaps(frame.assign(tautomer=frame.canonical.map(tautomer)).dropna(subset=["tautomer"]),
                              blocked) for frame in frames]
    audit["formula_groups_with_incomplete_tautomer_screen"] = incomplete
    audit["valid_organic_rows"] = {f.panel.iloc[0]: len(f) for f in frames}
    audit["rows_after_excluding_prior"] = {f.panel.iloc[0]: len(f) for f in cleaned if not f.empty}
    data = pd.concat(cleaned, ignore_index=True)
    cross = pd.Series(False, index=data.index)
    for key in KEYS4:
        cross |= data[key].ne("") & data.groupby(key)["panel"].transform("nunique").gt(1)
    data = data.loc[~cross].copy()
    ambiguous = data.groupby(["panel", "tautomer"]).canonical.transform("nunique").gt(1)
    data = data.loc[~ambiguous]
    group = ["panel", "series", "canonical"]
    spread = data.groupby(group).actual.transform("max") - data.groupby(group).actual.transform("min")
    data = data.loc[spread.le(.3)].copy()
    aggregate = data.groupby(group, as_index=False).agg(
        measured_logS=("actual", "median"), measurements=("actual", "size"),
        original_span=("actual", lambda y: y.max() - y.min()),
        raw_values=("raw_value", lambda y: "|".join(f"{n:.10g}" for n in y)),
        records=("record", lambda ids: "|".join(map(str, ids))))
    fixed = data.drop_duplicates(group)[group + ["source", "medium", "temperature_K", "raw_unit", "scaffold", "tautomer"]]
    eligible = aggregate.merge(fixed, on=group, validate="one_to_one").fillna({"scaffold": ""})
    for manifest_path in (ROOT / "weights/aqsoldb").glob("*/*/split.csv"):
        manifest = pd.read_csv(manifest_path).query("partition == 'train'")
        assert all(not (set(manifest[key].dropna()) & set(eligible[key])) for key in ("canonical",))
        assert set(manifest.canonical) <= set(prior[1].canonical)
    audit["final_molecules"] = eligible.groupby("panel").canonical.nunique().to_dict()
    audit["final_measurement_rows"] = eligible.groupby("panel").measurements.sum().to_dict()
    audit["final_series"] = eligible.groupby("panel").series.nunique().to_dict()
    return eligible.sort_values(group).reset_index(drop=True), audit


def select_pairs(eligible, bits, minimum=.6):
    records = []
    for panel, source in eligible.groupby("panel"):
        candidates = []
        for series, rows in source.groupby("series"):
            indices = rows.index.to_list()
            fps = [bits[s] for s in rows.canonical]
            for i, index in enumerate(indices):
                scores = similarities(fps[i], fps[i + 1:]) if i + 1 < len(fps) else []
                for j, score in enumerate(scores, start=i + 1):
                    if score >= minimum:
                        temp = eligible.loc[index, "temperature_K"]
                        distance = abs(temp - 298.15) if pd.notna(temp) else 0.
                        candidates.append((-float(score), distance, series, index, indices[j]))
        used = set()
        for negative, _, _, left, right in sorted(candidates):
            a, b = eligible.loc[left, "tautomer"], eligible.loc[right, "tautomer"]
            if a in used or b in used:
                continue
            used.update([a, b])
            records.append(dict(panel=panel, similarity=-negative, left_index=left, right_index=right))
    return pd.DataFrame(records)


def frozen_predictions(smiles, split, seed):
    predictor = Predictor.aqsol(split, seed, include_consensus=True)
    if predictor.errors or predictor.consensus_radius is None:
        raise RuntimeError(f"Incomplete frozen models for {split}/{seed}: {predictor.errors}")
    molecules = [parse(s) for s in smiles]
    estimates = {name: function(molecules) for name, (function, _) in predictor.models.items()}
    estimates["Ensemble"] = consensus(estimates)
    directory = WEIGHTS / split / str(seed)
    mlp = network()
    mlp.load_state_dict(torch.load(directory / "MLP.pt", map_location="cpu", weights_only=True))
    transform = joblib.load(directory / "transform.joblib")
    values = transform.transform([descriptors(mol) for mol in molecules]).astype("float32")
    estimates["MLP"] = predict(mlp, torch.from_numpy(values))
    estimates["GINE"] = estimates.pop("GNN")
    output = pd.DataFrame(estimates, index=pd.Index(smiles, name="canonical"))
    assert np.isfinite(output.to_numpy()).all()
    return output[list(MODELS)]


def cluster_labels(pairs):
    parents = list(range(len(pairs)))

    def root(index):
        while parents[index] != index:
            index = parents[index]
        return index

    owners = {}
    for i, row in enumerate(pairs.itertuples()):
        names = {("scaffold", value) for value in (row.left_scaffold, row.right_scaffold) if value}
        if row.panel == BIGSOL:
            names.add(("source", row.source))
        for name in names:
            parents[root(i)] = root(owners.setdefault(name, i))
    return [root(i) for i in range(len(pairs))]


def score_pairs(selection, measurements, estimates):
    pairs = selection.copy()
    fields = ("canonical", "measured_logS", "records", "raw_values", "original_span", "scaffold", "measurements")
    for side in ("left", "right"):
        for field in fields:
            pairs[f"{side}_{field}"] = measurements.loc[pairs[f"{side}_index"], field].to_numpy()
    for field in ("series", "source", "medium", "temperature_K", "raw_unit"):
        pairs[field] = measurements.loc[pairs.left_index, field].to_numpy()
    pairs["measured_gap"] = pairs.right_measured_logS - pairs.left_measured_logS
    pairs["measured_tie"] = pairs.measured_gap.abs().le(1e-8)
    pairs["observed_more_soluble"] = np.where(pairs.measured_tie, "tie", np.where(pairs.measured_gap.gt(0), "right", "left"))
    for model in MODELS:
        left, right = (estimates.loc[pairs[f"{side}_canonical"], model].to_numpy() for side in ("left", "right"))
        pairs[f"{model}_left"] = left
        pairs[f"{model}_right"] = right
        pairs[f"{model}_gap"] = right - left
        pairs[f"{model}_correct"] = (~pairs.measured_tie) & (np.sign(pairs.measured_gap) == np.sign(right - left))
    for _, frame in pairs.groupby("panel"):
        labels = pd.concat([frame.left_canonical, frame.right_canonical])
        assert labels.is_unique
    return pairs.drop(columns=["left_index", "right_index"])


def pair_summary(pairs, protocol):
    rng = np.random.default_rng(protocol["bootstrap_random_seed"])
    results = []
    for panel, table in pairs.groupby("panel"):
        table = table.assign(cluster=cluster_labels(table))
        choices = {"all_ge_0.6": table.similarity.ge(.6), "primary_ge_0.7": table.similarity.ge(.7),
                   "0.6-0.7": table.similarity.lt(.7), "0.7-0.8": table.similarity.ge(.7) & table.similarity.lt(.8),
                   "ge_0.8": table.similarity.ge(.8)}
        for band, selected in choices.items():
            for gap in protocol["absolute_logS_groups"]:
                frame = table.loc[selected & ~table.measured_tie & table.measured_gap.abs().ge(gap)]
                if frame.empty:
                    results.extend(dict(panel=panel, similarity_band=band, min_abs_gap=gap, model=name,
                                        n_pairs=0, correct=0, accuracy=np.nan, clusters=0) for name in MODELS)
                    continue
                successes = frame[[f"{name}_correct" for name in MODELS]]
                grouped = successes.groupby(frame.cluster)
                counts, sums = grouped.size().to_numpy(), grouped.sum().to_numpy()
                n_clusters = len(counts)
                if n_clusters >= 8:
                    weights = rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters),
                                              size=protocol["bootstrap_resamples"])
                    rates = (weights @ sums) / (weights @ counts)[:, None]
                    lower, upper = np.quantile(rates, [.025, .975], axis=0)
                    delta_lower, delta_upper = np.quantile(rates - rates[:, [0]], [.025, .975], axis=0)
                else:
                    lower = upper = delta_lower = delta_upper = [np.nan] * len(MODELS)
                for i, name in enumerate(MODELS):
                    correct = int(successes.iloc[:, i].sum())
                    results.append(dict(panel=panel, similarity_band=band, min_abs_gap=gap, model=name,
                                        n_pairs=len(frame), correct=correct, accuracy=correct / len(frame),
                                        clusters=n_clusters, sources=frame.source.nunique(),
                                        ci95_low=lower[i], ci95_high=upper[i],
                                        delta_vs_catboost=(correct - successes.iloc[:, 0].sum()) / len(frame),
                                        delta_ci95_low=delta_lower[i], delta_ci95_high=delta_upper[i]))
    return pd.DataFrame(results)


def query_bucket(smiles):
    return int.from_bytes(hashlib.sha256(smiles.encode()).digest()[:8], "big") % 5 == 0


def rank_shortlist(shortlist, estimates):
    results = {"Tanimoto": np.arange(len(shortlist))}
    if len(shortlist):
        results["Known experimental"] = np.argsort(-shortlist.measured_logS.to_numpy(), kind="stable")
        for name in MODELS:
            candidate_predictions = estimates.loc[shortlist.canonical, name].to_numpy()
            results[name] = np.argsort(-candidate_predictions, kind="stable")
    else:
        results.update({name: np.array([], dtype=int) for name in ("Known experimental", *MODELS)})
    return results


def top5_evaluation(measurements, estimates, bits):
    records = []
    for (panel, series), group in measurements.groupby(["panel", "series"]):
        query_mask = group.canonical.map(query_bucket)
        queries = group if panel == BIGSOL else group.loc[query_mask]
        catalog = group if panel == BIGSOL else group.loc[~query_mask]
        for query in queries.itertuples():
            pool = catalog.loc[catalog.tautomer.ne(query.tautomer)]
            scores = similarities(bits[query.canonical], [bits[s] for s in pool.canonical]) if len(pool) else np.array([])
            index = np.argsort(-scores, kind="stable")[:5]
            shortlist = pool.iloc[index].reset_index(drop=True)
            choices = rank_shortlist(shortlist, estimates)
            gain = shortlist.measured_logS.to_numpy() - query.measured_logS
            pool_gain = pool.measured_logS.to_numpy() - query.measured_logS
            for name, order in choices.items():
                candidate = shortlist.iloc[order[0]] if len(order) else None
                top1 = float(gain[order[0]]) if len(order) else np.nan
                recorded = dict(panel=panel, series=series, source=query.source, query=query.canonical,
                                query_logS=query.measured_logS, ranker=name, catalog_n=len(pool),
                                shortlist_n=len(shortlist), top1_smiles=candidate.canonical if candidate is not None else None,
                                top1_similarity=float(scores[index[order[0]]]) if len(order) else np.nan,
                                shortlist_smiles=json.dumps(shortlist.canonical.tolist()),
                                ranked_smiles=json.dumps(shortlist.iloc[order].canonical.tolist()),
                                top1_experimental_gain=top1)
                for threshold, symbol in ((1e-8, "positive"), (.3, "0_3"), (.5, "0_5"), (1., "1_0")):
                    recorded.update({
                        f"catalog_has_{symbol}": bool((pool_gain >= threshold).any()),
                        f"catalog_close_has_{symbol}": bool(((pool_gain >= threshold) & (scores >= .6)).any()),
                        f"shortlist_has_{symbol}": bool((gain >= threshold).any()),
                        f"shortlist_close_has_{symbol}": bool(((gain >= threshold) & (scores[index] >= .6)).any()),
                        f"top1_hit_{symbol}": bool(top1 >= threshold),
                    })
                records.append(recorded)
    return pd.DataFrame(records)


def top5_summary(detail):
    records = []
    for (panel, ranker), frame in detail.groupby(["panel", "ranker"]):
        for symbol in ("positive", "0_3", "0_5", "1_0"):
            available = frame[f"catalog_has_{symbol}"]
            good = frame[f"shortlist_has_{symbol}"]
            hit = frame[f"top1_hit_{symbol}"]
            assert (hit <= good).all()
            records.append(dict(panel=panel, ranker=ranker, threshold=symbol, queries=len(frame),
                                no_candidates=int(frame.shortlist_n.eq(0).sum()),
                                catalog_has=int(available.sum()), catalog_no_improvement=int((~available).sum()),
                                catalog_close_has=int(frame[f"catalog_close_has_{symbol}"].sum()),
                                shortlist_has=int(good.sum()), shortlist_close_has=int(frame[f"shortlist_close_has_{symbol}"].sum()),
                                shortlist_missed=int((available & ~good).sum()),
                                ranking_missed=int((good & ~hit).sum()),
                                top1_hits=int(hit.sum()), top1_close_hits=int((hit & frame.top1_similarity.ge(.6)).sum()),
                                hit_rate_all=hit.mean(),
                                hit_rate_when_available=hit.sum() / good.sum() if good.any() else np.nan,
                                mean_gain=frame.top1_experimental_gain.mean()))
    return pd.DataFrame(records)


def main():
    torch.set_num_threads(4)
    RDLogger.DisableLog("rdApp.warning")
    RDLogger.DisableLog("rdApp.error")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    measurements, audit = prepare_panel()
    print(f"Eligible molecules by panel: {audit['final_molecules']}", flush=True)
    unique = sorted(measurements.canonical.unique())
    bits = {smiles: fingerprint(parse(smiles)) for smiles in unique}
    selected = select_pairs(measurements, bits)
    if selected.empty:
        raise ValueError("No compatible structural analog pairs.")
    print(f"Matched pairs by panel: {selected.panel.value_counts().to_dict()}", flush=True)
    estimates = frozen_predictions(unique, protocol["model_training_split"], protocol["evaluation_seed"])
    pairs = score_pairs(selected, measurements, estimates)
    comparison = pair_summary(pairs, protocol)
    retrieval = top5_evaluation(measurements, estimates, bits)
    measurements.to_csv(OUT / "analog_measurements_extended.csv", index=False)
    estimates.to_csv(OUT / "analog_predictions_extended.csv")
    pairs.to_csv(OUT / "analog_pairs_extended.csv", index=False)
    comparison.to_csv(OUT / "analog_model_comparison.csv", index=False)
    retrieval.to_csv(OUT / "top5_evaluation.csv", index=False)
    top5_summary(retrieval).to_csv(OUT / "top5_summary_extended.csv", index=False)
    audit["selected_pairs"] = pairs.groupby("panel").size().to_dict()
    audit["raw_input_sha256"] = {name: hashlib.sha256((DATA / name).read_bytes()).hexdigest()
                                 for name in ("az_0.json", "az_1000.json", "biogen.csv")}
    audit["unique_test_molecules"] = len(unique)
    (OUT / "analog_extended_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
