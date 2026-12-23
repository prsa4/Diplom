import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from rdkit import RDLogger

from chemistry import fingerprint, identity, parse, similarities
from data_pipeline import KEYS, PROCESSED, RAW
from inference import MODELS, Predictor
from training import evaluate

URL = "https://entrepot.recherche.data.gouv.fr/api/access/datafile/156689?format=original"
SHA256 = "9aac87fbd70008212a43e88340ba3c42497663a415fc9bca7c43eb7887534187"
STRUCTURE_KEYS = KEYS[:-1]


def load_external(path):
    if not path.exists():
        with urlopen(URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("Unexpected checksum for OChemUnseen.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected checksum for OChemUnseen.")
    raw = pd.read_csv(path)
    if len(raw) != 2251 or set(raw.columns) != {"SMILES", "LogS"}:
        raise ValueError("Unexpected OChemUnseen schema or row count.")
    return raw


def screen(raw, sources):
    records, invalid = [], []
    for row in raw.itertuples():
        try:
            mol = parse(row.SMILES)
            keys = identity(mol)
        except (ValueError, RuntimeError):
            invalid.append(row.Index)
            continue
        records.append(dict(zip(KEYS, keys)) | {
            "row": row.Index, "logS": row.LogS,
            "has_carbon": any(atom.GetAtomicNum() == 6 for atom in mol.GetAtoms()),
        })
    candidates = pd.DataFrame(records)
    usable = candidates.has_carbon & np.isfinite(candidates.logS) & candidates.inchi_connectivity.ne("")
    overlap = pd.DataFrame({
        source: pd.DataFrame({key: candidates[key].isin(table[key].dropna()) &
                             candidates[key].ne("") for key in STRUCTURE_KEYS}).any(axis=1)
        for source, table in sources.items()
    })
    overlaps = overlap.any(axis=1)
    keep = candidates.loc[usable & ~overlaps].copy()
    duplicates = pd.DataFrame({
        key: keep[key].ne("") & keep[key].duplicated(keep=False) for key in STRUCTURE_KEYS
    }).any(axis=1)
    report = {
        "source_rows": len(raw), "invalid_or_unclassifiable_structures": len(invalid),
        "missing_or_nonfinite_target": int((~np.isfinite(candidates.logS)).sum()),
        "without_carbon": int((~candidates.has_carbon).sum()),
        "missing_inchi_connectivity": int(candidates.inchi_connectivity.eq("").sum()),
        "overlap_among_usable": {key: int((usable & overlap[key]).sum()) for key in sources},
        "overlap_removed": int((usable & overlaps).sum()),
        "external_duplicate_rows_removed": int(duplicates.sum()),
        "final_rows": int((~duplicates).sum()),
    }
    return keep.loc[~duplicates].reset_index(drop=True), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=RAW / "ochem_unseen.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.warning")
    import torch
    torch.set_num_threads(4)
    table_path = PROCESSED / "aqsoldb.csv"
    sources = {"aqsoldb": pd.read_csv(table_path), "esol": pd.read_csv(PROCESSED / "esol.csv")}
    external, audit = screen(load_external(args.source), sources)
    if external.empty:
        raise ValueError("No external rows after screening.")
    print(json.dumps(audit), flush=True)
    external.to_csv(args.run_dir / "ochem_external_manifest.csv", index=False)
    molecules = [parse(value) for value in external.canonical]
    query_fps = [fingerprint(mol) for mol in molecules]
    results = []
    for split in ("random", "scaffold"):
        directory = args.run_dir / "weights" / "aqsoldb" / split / str(args.seed)
        predictor = Predictor(directory, table_path)
        if predictor.errors:
            raise RuntimeError(f"Incomplete models for {split}: {predictor.errors}")
        train_scaffolds = set(pd.read_csv(directory / "split.csv").query(
            "partition == 'train'").scaffold.dropna())
        masks = {
            "all": np.ones(len(external), dtype=bool),
            "unseen_nonempty_scaffold": external.scaffold.ne("") & ~external.scaffold.isin(train_scaffolds),
        }
        nearest = np.array([similarities(query, predictor.index).max() for query in query_fps])
        for name in (*MODELS, "LightGBM"):
            if name in predictor.models:
                predict, radius = predictor.models[name]
            else:
                predict = predictor._load(name)
                radius = json.loads((directory / f"{name}_interval.json").read_text())["radius"]
            prediction = predict(molecules)
            pd.DataFrame({"row": external.row, "prediction": prediction, "nearest_train": nearest,
                          "lower": prediction - radius, "upper": prediction + radius}).to_csv(
                args.run_dir / f"ochem_{split}_{name}_predictions.csv", index=False
            )
            for group, mask in masks.items():
                target = external.logS[mask]
                estimate = prediction[mask]
                if len(target) < 2:
                    continue
                results.append({"train_split": split, "seed": args.seed, "model": name,
                                "external_group": group, "n": len(target), **evaluate(target, estimate),
                                "bias": float((estimate - target).mean()),
                                "coverage": float((abs(estimate - target) <= radius).mean()),
                                "interval_width": 2 * radius})
            print(split, name, flush=True)
    pd.DataFrame(results).to_csv(args.run_dir / "ochem_external_metrics.csv", index=False)
    audit.update({"source_doi": "10.57745/USDYEA", "sha256": SHA256,
                  "endpoint": "Author-curated thermodynamic water logS around pH 7 (±1); no per-row protocol in this file.",
                  "overlap_keys": STRUCTURE_KEYS})
    (args.run_dir / "ochem_external_audit.json").write_text(json.dumps(audit, indent=2) + "\n",
                                                           encoding="utf-8")


if __name__ == "__main__":
    main()
