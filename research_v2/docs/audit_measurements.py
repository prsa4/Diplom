import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chemistry import parse

SOURCES = ROOT / "data/source_audit"
OUT = ROOT / "docs/figures/measurement_audit"
MODELS = ("CatBoost", "LightGBM", "GNN", "Hybrid")
A262_LINK = "https://pubmed.ncbi.nlm.nih.gov/2380990/"
FINDINGS = {
    "A-2622": "AqSolDB enrichment flags multi-constituent material (UVCB).",
    "A-2319": "AqSolDB enrichment labels this value Prediction; OChem reports a different CAS.",
    "A-2642": "AqSolDB enrichment labels the material UVCB; OChem uses the same CAS.",
    "B-2402": "Reverse conversion matches PubChem 4.4e-8 mg/L; experiment and isomer still unknown.",
    "OC:1001": "A262 citation is unrelated to these solubility measurements; value not independently confirmed.",
    "OC:977": "A262 citation is unrelated to these solubility measurements; value not independently confirmed.",
}


def canonical(smiles):
    try:
        return Chem.MolToSmiles(parse(smiles))
    except (ValueError, RuntimeError):
        return None


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def simple_logs(raw):
    unit = raw["UNIT {Water solubility}"].fillna("")
    value = numeric(raw["Water solubility"])
    out = value.where(unit.eq("log(mol/L)"), np.nan)
    return out.mask(unit.isin(["-log(mol/L)", "-log(M)"]), -value)


def link_external(unseen, curated, clean, raw):
    curated = curated.assign(canonical=curated.SMILES.map(canonical))
    clean = clean.assign(canonical=clean.SMILES.map(canonical))
    exact = dict(tuple(curated.groupby("SMILES")))
    by_canonical = dict(tuple(curated.groupby("canonical")))
    labels = dict(tuple(clean.groupby("canonical")))
    by_cas = dict(tuple(raw.dropna(subset=["ARTICLEID", "CASRN"]).groupby(["ARTICLEID", "CASRN"])))
    by_external = dict(tuple(raw.dropna(subset=["ARTICLEID", "EXTERNALID"]).groupby(["ARTICLEID", "EXTERNALID"])))
    evidence, originals = [], []
    for row, smiles, actual in unseen.itertuples():
        key = canonical(smiles)
        candidates = exact.get(smiles)
        rule = "exact SMILES"
        if candidates is None:
            candidates = by_canonical.get(key)
            rule = "canonical isomeric SMILES"
        result = {"row": row, "published_logS": actual, "curated_match": "unresolved",
                  "curated_candidates": len(candidates) if candidates is not None else 0}
        if candidates is not None and len(candidates) == 1:
            entry = candidates.iloc[0]
            result.update(curated_match=rule, curated_id=entry.ID, name=entry.NAME,
                          cas=entry.CASRN, article=entry.ARTICLEID, reference=entry.Reference,
                          curated_temperature=entry.Temperature, curated_sd=entry.SDi,
                          curated_same_smiles=(entry.SMILES == smiles))
            stored = labels.get(key)
            if stored is not None:
                supported = stored.Reference.eq(entry.Reference) & np.isclose(
                    stored["LogS (Format)"], actual, rtol=0, atol=1e-6)
                result["clean_label_matches"] = int(supported.sum())
            source = by_cas.get((entry.ARTICLEID, entry.CASRN))
            source_rule = "ARTICLEID+CASRN"
            if source is None or pd.notna(entry.EXTERNALID):
                by_id = by_external.get((entry.ARTICLEID, entry.EXTERNALID))
                if by_id is not None:
                    same_cas = by_id.CASRN.eq(entry.CASRN) if pd.notna(entry.CASRN) else pd.Series(True, index=by_id.index)
                    if same_cas.any():
                        source = by_id[same_cas]
                        source_rule = "ARTICLEID+EXTERNALID"
            if source is not None:
                result["raw_candidates"] = len(source)
                recomputed = simple_logs(source)
                supported = np.isclose(recomputed, actual, rtol=0, atol=1e-6)
                result["raw_direct_log_matches"] = int(supported.sum())
                for (raw_row, original), converted in zip(source.iterrows(), recomputed):
                    originals.append({
                        "row": row, "raw_row": raw_row, "link_rule": source_rule, "article": entry.ARTICLEID,
                        "pmid": original.PUBMEDID, "cas": original.CASRN, "raw_name": original.NAME,
                        "raw_value": original["Water solubility"], "raw_unit": original["UNIT {Water solubility}"],
                        "recomputed_direct_logS": converted, "raw_temperature": original.Temperature,
                        "raw_temperature_unit": original["UNIT {Temperature}"], "raw_ph": original.pH,
                        "raw_mw": original.MW, "raw_comment": original["comment (chemical)"],
                        "reported_logS": actual, "original_smiles_equals_published": original.SMILES == smiles,
                    })
        evidence.append(result)
    return pd.DataFrame(evidence), pd.DataFrame(originals)


def prediction_tables(aq, links):
    internal_root = ROOT / "weights/aqsoldb/scaffold/42"
    external_root = ROOT / "weights/recheck"
    internal = aq.dropna(subset=["canonical"]).rename(columns={"ID": "case", "Solubility": "actual"})
    external = pd.read_csv(external_root / "ochem_external_manifest.csv")
    external = external.merge(links, on="row", validate="one_to_one").rename(columns={"logS": "actual"})
    external["case"] = external.row.map(lambda row: f"OC:{row}")
    external["MolWt"] = external.canonical.map(lambda smiles: Descriptors.MolWt(parse(smiles)))
    for model in MODELS:
        predictions = pd.read_csv(internal_root / f"{model}_predictions.csv")
        internal = internal.merge(predictions[["canonical", "actual", "predicted"]].rename(
            columns={"actual": "saved_actual", "predicted": model}),
                                  on="canonical", validate="one_to_one")
        assert np.allclose(internal.actual, internal.pop("saved_actual"), atol=1e-8, rtol=0)
        predictions = pd.read_csv(external_root / f"ochem_scaffold_{model}_predictions.csv")
        external = external.merge(predictions[["row", "prediction"]].rename(columns={"prediction": model}),
                                  on="row", validate="one_to_one")
    assert len(internal) == 965 and len(external) == 1546
    return internal, external


def select_controls(test, anchors):
    available = test.loc[(test[["CatBoost", "LightGBM", "Hybrid"]].mean(axis=1) - test.actual).abs().le(.3)].copy()
    controls = []
    for case in anchors[:3]:
        anchor = test.loc[test.case.eq(case)].iloc[0]
        distance = (available.actual - anchor.actual).abs() + (
            np.log10(available.MolWt) - np.log10(anchor.MolWt)).abs()
        match = distance.idxmin()
        controls.append(available.loc[match, "case"])
        available = available.drop(match)
    return controls


def main():
    RDLogger.DisableLog("rdApp.warning")
    RDLogger.DisableLog("rdApp.error")
    OUT.mkdir(parents=True, exist_ok=True)
    aq = pd.read_csv(ROOT / "data/raw/aqsoldb.csv")
    enriched = pd.read_csv(SOURCES / "AqSolDB_Enriched_for_AqSolDBc.csv")
    aq = aq.merge(enriched[["ID", "SMILES", "InChIKey", "Solubility", "CAS", "Composition",
                            "Dataset", "HasError", "ErrorType"]], on="ID", validate="one_to_one", suffixes=("", "_ref"))
    assert len(aq) == 9982 and aq.SMILES.eq(aq.SMILES_ref).all() and aq.InChIKey.eq(aq.InChIKey_ref).all()
    assert np.allclose(aq.Solubility, aq.Solubility_ref, atol=1e-10, rtol=0)
    flags = aq.loc[aq.HasError.eq("Yes"), ["ID", "ErrorType"]].rename(
        columns={"ID": "source_id", "ErrorType": "source_quality_flag"})
    aq["canonical"] = aq.SMILES.map(canonical)
    raw = pd.read_csv(SOURCES / "OChem.csv", low_memory=False)
    links, originals = link_external(pd.read_csv(ROOT / "data/raw/ochem_unseen.csv"),
                                    pd.read_csv(SOURCES / "OChemCurated.csv"),
                                    pd.read_csv(SOURCES / "OChem_Clean.csv"), raw)
    links.to_csv(OUT / "ochem_provenance.csv", index=False)
    originals.to_csv(OUT / "ochem_raw_candidates.csv", index=False)
    internal, external = prediction_tables(aq, links)
    records = []
    groups = {"Aq flagged": internal[internal.HasError.eq("Yes")], "Aq unflagged": internal[internal.HasError.eq("No")],
              "OC A262": external[external.article.eq("A262")],
              "OC other linked": external[external.article.notna() & external.article.ne("A262")],
              "OC unmatched": external[external.article.isna()], "OC full": external}
    for group, frame in groups.items():
        full = internal if group.startswith("Aq") else external
        for model in MODELS:
            error = frame[model] - frame.actual
            records.append(dict(group=group, model=model, n=len(frame), bias=error.mean(),
                                mae=error.abs().mean(), rmse=np.sqrt(error.pow(2).mean()),
                                pct_ae_gt2=100 * error.abs().gt(2).mean(),
                                fraction_of_dataset_squared_error=error.pow(2).sum() /
                                (full[model] - full.actual).pow(2).sum()))
    pd.DataFrame(records).to_csv(OUT / "source_group_errors.csv", index=False)
    cases = []
    aq_errors = ["B-2402", "A-2622", "A-2084", "C-2383"]
    oc_errors = ["OC:1001", "OC:977", "OC:1541", "OC:1692"]
    for dataset, frame, selected in [("AqSolDB", internal, aq_errors), ("OChemUnseen", external, oc_errors)]:
        for category, chosen in [("large error", selected), ("control", select_controls(frame, selected))]:
            cases.extend({"case_type": category, "dataset": dataset, "case": row.case}
                         for row in frame[frame.case.isin(chosen)].itertuples())
    overlap = pd.read_csv(ROOT / "docs/figures/error_analysis/canonical_overlap_labels.csv").head(6)
    cases.extend({"case_type": "cross-source contrast", "dataset": "both", "case": r.ID, "row": r.row}
                 for r in overlap.itertuples())
    panel = pd.DataFrame(cases)
    assert len(panel) == 20
    aq_columns = ["ID", "Name", "CAS", "Composition", "Dataset", "HasError", "ErrorType", "Solubility", "MolWt"]
    oc_columns = ["row", "published_logS", "curated_match", "curated_id", "name", "cas", "article",
                  "reference", "curated_temperature", "raw_candidates", "raw_direct_log_matches"]
    panel["row"] = panel["row"].fillna(panel.case.str.extract(r"^OC:(\d+)$")[0].astype(float))
    panel = panel.merge(aq[aq_columns], left_on="case", right_on="ID", how="left", validate="many_to_one")
    panel = panel.merge(links[oc_columns], on="row", how="left", validate="many_to_one")
    single = originals.groupby("row").filter(lambda group: len(group) == 1)
    panel = panel.merge(single[["row", "pmid", "raw_value", "raw_unit", "raw_temperature",
                                "raw_temperature_unit", "raw_ph"]], on="row", how="left", validate="many_to_one")
    panel_predictions = pd.concat([frame[["case", "actual", *MODELS]] for frame in (internal, external)])
    panel = panel.merge(panel_predictions, on="case", how="left", validate="many_to_one")
    panel["review_note"] = panel.case.map(FINDINGS)
    panel["verified_citation"] = panel.pmid.map(lambda pmid: A262_LINK if pmid == 2380990 else None)
    panel.to_csv(OUT / "review_panel.csv", index=False)
    flags.to_csv(ROOT / "experiments/aqsoldb_label_flags.csv", index=False)
    (OUT / "input_hashes.json").write_text(json.dumps({
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(SOURCES.iterdir()) if path.is_file()
    }, indent=2) + "\n", encoding="utf-8")
    print(links.curated_match.value_counts().to_string(), flush=True)
    print(f"AqSolDB flagged: {aq.HasError.eq('Yes').sum()} / {len(aq)}", flush=True)
    print(f"A262: {links.article.eq('A262').sum()} before screening, {len(groups['OC A262'])} in fixed external test",
          flush=True)


if __name__ == "__main__":
    main()
