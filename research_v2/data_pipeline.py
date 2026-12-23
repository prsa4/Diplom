import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from chemistry import DESCRIPTORS, descriptors, identity, parse

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "experiments"
SOURCES = {
    "aqsoldb": (
        "https://dataverse.harvard.edu/api/access/datafile/3407241?format=original",
        "7c47e021d03a5720f53cfddb7aef90c8911ea276a36306c839798733d8630332",
        "SMILES", "Solubility", "ID", 9982,
    ),
    "esol": (
        "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv",
        "8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189",
        "smiles", "measured log solubility in mols per litre", "Compound ID", 1128,
    ),
}
KEYS = ["canonical", "connectivity", "parent", "inchi_connectivity", "scaffold"]
PARTS = ["train", "validation", "calibration", "test"]


def read_source(name, download=False):
    url, expected, _, _, _, rows = SOURCES[name]
    path = RAW / f"{name}.csv"
    payload = path.read_bytes() if path.exists() else None
    if payload is None and download:
        with urlopen(url, timeout=60) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() == expected:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
    if payload is None:
        raise FileNotFoundError(f"{path}: запустите data_pipeline.py --download")
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"SHA-256 не совпадает для {path}")
    table = pd.read_csv(path)
    if len(table) != rows:
        raise ValueError(f"Неожиданное число строк в {path}")
    return table


def summary(values):
    return {key: float(value) for key, value in values.describe().items()}


def curate(name, raw):
    _, _, smiles_col, target_col, id_col, _ = SOURCES[name]
    records, rejected = [], []
    for row_id, row in raw.iterrows():
        smiles, target = row[smiles_col], row[target_col]
        try:
            mol = parse(smiles)
        except ValueError:
            rejected.append((row_id, "invalid_smiles"))
            continue
        if not np.isfinite(target):
            rejected.append((row_id, "missing_target"))
            continue
        stereo = Chem.FindPotentialStereo(mol)
        records.append(dict(zip(KEYS, identity(mol))) | {
            "source_row": row_id, "source_id": row[id_col], "original_smiles": smiles,
            "logS": target, "stereo_defined": sum(
                x.specified == Chem.StereoSpecified.Specified for x in stereo
            ), "stereo_unspecified": sum(
                x.specified == Chem.StereoSpecified.Unspecified for x in stereo
            ), "components": len(Chem.GetMolFrags(mol)), "charge": Chem.GetFormalCharge(mol),
            "has_carbon": any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()),
        })
    all_rows = pd.DataFrame(records)
    groups = all_rows.groupby("canonical", sort=True)
    counts = groups.size()
    spread = groups.logS.max() - groups.logS.min()
    ready = groups.first().reset_index()
    ready["logS"] = groups.logS.median().to_numpy()
    ready["replicates"] = counts.to_numpy()
    feature_frame = pd.DataFrame(
        [descriptors(parse(s)) for s in ready.canonical], columns=DESCRIPTORS
    )
    ready = pd.concat([ready, feature_frame], axis=1)
    audit = {
        "source_rows": len(raw), "columns": list(raw.columns),
        "source_missing": {c: int(n) for c, n in raw.isna().sum().items()},
        "unique_raw_smiles": int(raw[smiles_col].str.strip().nunique()),
        "rejected": len(rejected), "canonical_unique": len(ready),
        "canonical_duplicate_groups": int((counts > 1).sum()),
        "canonical_conflict_groups": int((spread > 1e-8).sum()),
        "canonical_max_spread": float(spread.max()),
        "stereo_defined": int((ready.stereo_defined > 0).sum()),
        "stereo_unspecified": int((ready.stereo_unspecified > 0).sum()),
        "stereo_variant_groups": int((ready.groupby("connectivity").size() > 1).sum()),
        "multicomponent": int((ready.components > 1).sum()),
        "non_neutral_net_charge": int((ready.charge != 0).sum()),
        "no_carbon": int((~ready.has_carbon).sum()),
        "acyclic": int(ready.scaffold.eq("").sum()),
        "scaffold_count_including_empty": int(ready.scaffold.nunique()),
        "numeric_summary": {c: summary(ready[c]) for c in ("logS", *DESCRIPTORS)},
        "descriptor_missing": {c: int(ready[c].isna().sum()) for c in DESCRIPTORS},
    }
    if "Group" in raw:
        audit["reliability_groups"] = {k: int(v) for k, v in raw.Group.value_counts().items()}
        audit["source_occurrences"] = summary(raw.Ocurrences)
        audit["source_sd_multiple_occurrences"] = summary(raw.loc[raw.Ocurrences > 1, "SD"])
        audit["source_id_prefixes"] = {
            k: int(v) for k, v in raw.ID.str.extract(r"^([^-]+)", expand=False).value_counts().items()
        }
    all_rows.to_csv(PROCESSED / f"{name}_records.csv", index=False)
    pd.DataFrame(rejected, columns=["source_row", "reason"]).to_csv(
        PROCESSED / f"{name}_rejected.csv", index=False
    )
    all_rows[all_rows.canonical.isin(spread[spread > 1e-8].index)].to_csv(
        PROCESSED / f"{name}_conflicts.csv", index=False
    )
    ready.to_csv(PROCESSED / f"{name}.csv", index=False)
    return ready, audit


def overlap(aq, esol):
    results = {}
    for key in KEYS[:-1]:
        pairs = aq.loc[aq[key].ne(""), [key, "logS", "source_id", "source_row"]].merge(
            esol.loc[esol[key].ne(""), [key, "logS", "source_id", "source_row"]],
            on=key, suffixes=("_aq", "_esol"),
        )
        delta = (pairs.logS_aq - pairs.logS_esol).abs()
        results[key] = {
            "unique_shared_keys": int(pairs[key].nunique()),
            "esol_rows_matched": int(pairs.source_row_esol.nunique()),
            "pairs": len(pairs), "equal_1e-8": int((delta <= 1e-8).sum()),
            "within_0_05": int((delta <= 0.05).sum()),
            "median_absolute_difference": float(delta.median()) if len(delta) else None,
        }
        pairs.assign(abs_difference=delta).to_csv(PROCESSED / f"overlap_{key}.csv", index=False)
    return results


def split(table, method, seed):
    keys = KEYS if method == "scaffold" else KEYS[:-1]
    parents = list(range(len(table)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for key in keys:
        seen = {}
        for i, value in enumerate(table[key].fillna("")):
            if value or key == "scaffold":
                leader = seen.setdefault(value, i)
                parents[root(i)] = root(leader)
    components = {}
    for i in range(len(table)):
        components.setdefault(root(i), []).append(i)
    rng = np.random.default_rng(seed)
    groups = list(components.values())
    groups = [groups[i] for i in rng.permutation(len(groups))]
    groups.sort(key=len, reverse=True)
    assigned = np.empty(len(table), dtype=object)
    remaining = np.array([0.7, 0.1, 0.1, 0.1]) * len(table)
    for group in groups:
        partition = int(remaining.argmax())
        assigned[group] = PARTS[partition]
        remaining[partition] -= len(group)
    manifest = table[KEYS].assign(partition=assigned)
    if set(assigned) != set(PARTS):
        raise ValueError("Недостаточно структурных групп для четырёх выборок.")
    for key in keys:
        checked = manifest if key == "scaffold" else manifest[manifest[key].fillna("").ne("")]
        if checked.groupby(key).partition.nunique().max() > 1:
            raise RuntimeError(f"Утечка разбиения по {key}")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.warning")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    tables, audits = {}, {}
    for name in SOURCES:
        tables[name], audits[name] = curate(name, read_source(name, args.download))
    audits["overlap"] = overlap(tables["aqsoldb"], tables["esol"])
    (RESULTS / "data_audit.json").write_text(json.dumps(audits, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for ax, column in zip(axes.flat, ("logS", "MolWt", "MolLogP", "TPSA")):
        for name, table in tables.items():
            ax.hist(table[column].dropna(), bins=40, density=True, histtype="step", label=name)
        ax.set_xlabel(column)
        ax.set_ylabel("Плотность")
    axes[0, 0].legend()
    fig.savefig(RESULTS / "data_distributions.png", dpi=160)


if __name__ == "__main__":
    main()
