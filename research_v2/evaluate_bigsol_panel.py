import hashlib
import json
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

from chemistry import fingerprint, identity, parse, similarities
from data_pipeline import KEYS, PROCESSED, RAW, ROOT
from inference import CONSENSUS, Predictor, consensus
from training import evaluate

SOURCE = ROOT / "data/bigsol_panel"
OUTPUT = ROOT / "experiments/bigsol_aqueous_panel"
CHECKSUMS = {
    "BigSolDBv2.2.csv": "a1e12ae9575319ac4f89fea6a63a6422",
    "BigSolDBv2.2_methods.csv": "4e7a688055d0e8ebf4c8c3a202b29b7c",
    "BigSolDBv2.2_solid_forms.csv": "3a077abad5373f52341f7915a9a38757",
}


def read_source(name):
    path = SOURCE / name
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "md5").hexdigest() == CHECKSUMS[name], name
    return pd.read_csv(path, dtype={"CAS": str})


def keyed_structures(smiles):
    records = []
    for value in pd.unique(smiles.dropna()):
        try:
            mol = parse(value)
            keys = identity(mol)
        except (ValueError, RuntimeError):
            continue
        records.append(dict(zip(KEYS, keys)) | {
            "SMILES": value,
            "neutral_single_organic": Chem.GetFormalCharge(mol) == 0
            and len(Chem.GetMolFrags(mol)) == 1
            and any(atom.GetAtomicNum() == 6 for atom in mol.GetAtoms()),
        })
    return pd.DataFrame(records)


def build_panel():
    raw = read_source("BigSolDBv2.2.csv").reset_index(names="source_row")
    methods = read_source("BigSolDBv2.2_methods.csv").rename(columns={"doi": "Source"})
    solids = read_source("BigSolDBv2.2_solid_forms.csv").rename(columns={"doi": "Source"})
    water = raw.loc[raw.SMILES_Solvent.eq("O")]
    ambient = water.loc[water.Temperature_K.between(297.65, 298.65)]
    dilute = ambient.loc[ambient["Solubility(mole_fraction)"].gt(0)
                         & ambient["Solubility(mole_fraction)"].le(.01)
                         & np.isfinite(ambient["LogS(mol/L)"])]
    assert np.allclose(dilute["LogS(mol/L)"], np.log10(dilute["Solubility(mol/L)"]), atol=1e-8, rtol=0)
    protocol = dilute.merge(methods, how="left", on="Source", validate="many_to_one")
    protocol = protocol.loc[protocol.solubility_type.eq("equilibrium") &
                            protocol.temperature_control.eq("thermostated") &
                            protocol.method.notna() & protocol.method.ne("not_reported")]
    structural = protocol.merge(keyed_structures(protocol.SMILES_Solute),
                                left_on="SMILES_Solute", right_on="SMILES", validate="many_to_one")
    organic = structural.loc[structural.neutral_single_organic & structural.inchi_connectivity.ne("")]
    solid_keys = ["Source", "SMILES_Solute", "solid_form_label"]
    physical = ["solid_phase_control", "phase_change_observed", "solid_form"]
    solids = solids[solid_keys + physical].drop_duplicates()
    solids = solids.loc[~solids.duplicated(solid_keys, keep=False)]
    organic = organic.merge(solids, on=solid_keys, how="left", validate="many_to_one")
    form_ok = organic.loc[~organic.solid_form.isin(["salt", "hydrate", "solvate"])
                           & ~organic.phase_change_observed.isin(
                               ["polymorph_transition", "hydrate_formation", "solvate_formation", "dehydration"])]

    curated = pd.read_csv(ROOT / "data/source_audit/OChemCurated.csv", dtype={"CASRN": str})
    aq_enriched = pd.read_csv(ROOT / "data/source_audit/AqSolDB_Enriched_for_AqSolDBc.csv", dtype={"CAS": str})
    references = {
        "AqSolDB": pd.read_csv(PROCESSED / "aqsoldb.csv"),
        "ESOL": pd.read_csv(PROCESSED / "esol.csv"),
        "OChemUnseen": keyed_structures(pd.read_csv(RAW / "ochem_unseen.csv").SMILES),
        "OChemCurated": keyed_structures(curated.SMILES),
    }
    overlaps = pd.DataFrame(index=form_ok.index)
    for name, reference in references.items():
        overlaps[name] = False
        for key in KEYS[:-1]:
            overlaps[name] |= form_ok[key].ne("") & form_ok[key].isin(reference[key].dropna())
    for name, numbers in {"AqSolDB": aq_enriched.CAS, "OChemCurated": curated.CASRN}.items():
        overlaps[name] |= form_ok.CAS.notna() & form_ok.CAS.isin(numbers.dropna())
    retained = form_ok.loc[~overlaps.any(axis=1)].copy()
    ambiguous = retained.groupby("inchi_connectivity").canonical.transform("nunique").gt(1)
    eligible = retained.loc[~ambiguous].copy()
    eligible["phase_checked"] = (eligible.phase_change_observed.eq("none") &
                                  eligible.solid_phase_control.isin(["xrd_before_after", "dsc_before_after"]))
    eligible = eligible.rename(columns={"LogS(mol/L)": "actual"})
    per_paper = eligible.groupby(["canonical", "Source"], as_index=False).actual.median()
    panel = per_paper.groupby("canonical", as_index=False).agg(
        actual=("actual", "median"), publications=("Source", "size"))
    panel = panel.merge(eligible[["canonical", "Compound_Name", "CAS", "scaffold"]].drop_duplicates("canonical"),
                        on="canonical", validate="one_to_one")
    panel["phase_checked"] = panel.canonical.map(eligible.groupby("canonical").phase_checked.all())
    audit = {name: {"rows": len(frame), "solute_smiles": frame.SMILES_Solute.nunique()} for name, frame in {
        "water": water, "ambient": ambient, "dilute": dilute, "documented_protocol": protocol,
        "neutral_organic": organic, "form_eligible": form_ok, "retained_measurements": eligible,
    }.items()}
    audit.update(overlap_counts={name: int(count) for name, count in overlaps.sum().items()},
                 overlap_union=int(overlaps.any(axis=1).sum()), ambiguous_rows=int(ambiguous.sum()),
                 final_molecules=len(panel), final_publications=int(eligible.Source.nunique()),
                 measurement_methods=eligible.method.value_counts().to_dict(), phase_checked_rows=int(eligible.phase_checked.sum()),
                 input_md5=CHECKSUMS)
    return eligible, panel, audit


def panel_predictions(panel, split):
    predictor = Predictor.aqsol(split, include_consensus=True)
    if predictor.errors or predictor.consensus_radius is None:
        raise RuntimeError(f"Incomplete frozen models for {split}: {predictor.errors}")
    molecules = [parse(smiles) for smiles in panel.canonical]
    estimates = {name: function(molecules) for name, (function, _) in predictor.models.items()}
    estimates[CONSENSUS] = consensus(estimates)
    radii = {name: radius for name, (_, radius) in predictor.models.items()} | {CONSENSUS: predictor.consensus_radius}
    table = panel.assign(split=split, nearest_train=[
        similarities(fingerprint(mol), predictor.index).max() for mol in molecules
    ])
    manifest = pd.read_csv(predictor.directory / "split.csv")
    known = manifest.loc[manifest.partition.eq("train"), "scaffold"].dropna()
    table["novel_scaffold"] = table.scaffold.ne("") & ~table.scaffold.isin(known)
    for name, values in estimates.items():
        table[f"{name}_prediction"] = values
        table[f"{name}_covered"] = (table.actual - values).abs().le(radii[name])
    return table, estimates.keys()


def compare_analogs(eligible, combined):
    per_paper = eligible.groupby(["Source", "canonical"], as_index=False).actual.median()
    fingerprints = {smiles: fingerprint(parse(smiles)) for smiles in per_paper.canonical.unique()}
    pairs = []
    same_paper = close = 0
    for doi, rows in per_paper.groupby("Source"):
        for left, right in combinations(rows.itertuples(), 2):
            same_paper += 1
            score = similarities(fingerprints[left.canonical], [fingerprints[right.canonical]])[0]
            if score < .4:
                continue
            close += 1
            gap = right.actual - left.actual
            if abs(gap) >= 1:
                pairs.append(dict(source=doi, left=left.canonical, right=right.canonical,
                                  similarity=score, measured_gap=gap))
    summary = {"same_publication_pairs": same_paper, "similarity_gte_0_4": close,
               "similarity_gte_0_4_and_gap_gte_1": len(pairs)}
    for split, table in combined.groupby("split"):
        table = table.set_index("canonical")
        for column in (name for name in table if name.endswith("_prediction")):
            count = 0
            for pair in pairs:
                gap = table.loc[pair["right"], column] - table.loc[pair["left"], column]
                pair[f"{split}_{column}_gap"] = gap
                count += int(np.sign(gap) == np.sign(pair["measured_gap"]))
            summary[f"{split}_{column}_correct"] = count
    return pd.DataFrame(pairs), summary


def main():
    torch.set_num_threads(4)
    RDLogger.DisableLog("rdApp.warning")
    RDLogger.DisableLog("rdApp.error")
    eligible, panel, audit = build_panel()
    if len(panel) < 2:
        raise ValueError(f"Too few structurally disjoint observations: {audit}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    eligible.to_csv(OUTPUT / "measurements.csv", index=False)
    results, predictions = [], []
    for split in ("random", "scaffold"):
        table, names = panel_predictions(panel, split)
        predictions.append(table)
        for cohort, frame in {"all": table, "novel_scaffold": table[table.novel_scaffold],
                              "phase_checked": table[table.phase_checked]}.items():
            if len(frame) < 2:
                continue
            for name in names:
                estimate = frame[f"{name}_prediction"]
                results.append(dict(split=split, cohort=cohort, model=name, n=len(frame),
                                    **evaluate(frame.actual, estimate),
                                    bias=(estimate - frame.actual).mean(),
                                    coverage=frame[f"{name}_covered"].mean()))
    combined = pd.concat(predictions, ignore_index=True)
    combined.to_csv(OUTPUT / "predictions.csv", index=False)
    pairs, ranking = compare_analogs(eligible, combined)
    pairs.to_csv(OUTPUT / "same_publication_analog_pairs.csv", index=False)
    audit["analog_ranking"] = ranking
    metrics = pd.DataFrame(results)
    metrics.to_csv(OUTPUT / "metrics.csv", index=False)
    (OUTPUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(metrics.query("cohort == 'all'").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
