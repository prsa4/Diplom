import argparse
import json

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors3D

from chemistry import DESCRIPTORS, parse
from data_pipeline import PROCESSED, RESULTS, ROOT
from training import evaluate, preprocessor

ORGANIC_ELEMENTS = {1, 6, 7, 8, 9, 15, 16, 17, 35, 53}


def strict_geometry_eligible(smiles):
    mol = parse(smiles)
    return (all(atom.GetAtomicNum() in ORGANIC_ELEMENTS and atom.GetNumRadicalElectrons() == 0
                for atom in mol.GetAtoms())
            and all(item.specified == Chem.StereoSpecified.Specified
                    for item in Chem.FindPotentialStereo(mol)))


def features(smiles):
    mol = Chem.AddHs(parse(smiles))
    parameters = AllChem.ETKDGv3()
    parameters.enforceChirality = True
    parameters.randomSeed = 42
    parameters.timeout = 2
    parameters.maxIterations = 100
    parameters.pruneRmsThresh = 0.3
    ids = AllChem.EmbedMultipleConfs(mol, numConfs=3, params=parameters)
    if not len(ids):
        return None
    values = [list(Descriptors3D.CalcMolDescriptors3D(mol, confId=i).values()) for i in ids]
    return np.mean(values, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict-stereo", action="store_true",
                        help="Исключить неоднозначную конфигурацию и ненулевой суммарный заряд.")
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.warning")
    seed = 42
    table = pd.read_csv(PROCESSED / "aqsoldb.csv")
    manifest = pd.read_csv(ROOT / "weights/aqsoldb/scaffold/42/split.csv")
    table = table.merge(manifest[["canonical", "partition"]], on="canonical", validate="one_to_one")
    table = table[(table.components == 1) & (table.HeavyAtomCount <= 35)]
    if args.strict_stereo:
        table = table[table.charge.eq(0)]
        table = table[table.canonical.map(strict_geometry_eligible)]
    parts, populations = {}, {}
    for part, count in (("train", 1200), ("validation", 200), ("test", 250)):
        available = table[table.partition.eq(part)]
        candidates = available.sample(min(len(available), count), random_state=seed)
        retained, calculated = [], []
        for index, smiles in candidates.canonical.items():
            try:
                row = features(smiles)
            except (RuntimeError, ValueError, OverflowError):
                row = None
            if row is not None and np.isfinite(row).all():
                retained.append(index)
                calculated.append(row)
        subset = candidates.loc[retained]
        parts[part] = (subset[list(DESCRIPTORS)].to_numpy(), np.asarray(calculated), subset.logS.to_numpy())
        populations[part] = {"eligible": len(available), "sampled": len(candidates), "retained": len(subset)}
        print(part, populations[part], flush=True)
    results = {"split": "scaffold", "seed": seed, "populations": populations}
    if args.strict_stereo:
        results["criteria"] = {"max_heavy_atoms": 35, "components": 1, "net_charge": 0,
                               "all_detected_stereo_elements_specified": True,
                               "atomic_numbers": sorted(ORGANIC_ELEMENTS), "radicals": False}
        results["conformers"] = {"method": "ETKDGv3", "max_per_structure": 3,
                                 "enforce_chirality": True, "aggregation": "unweighted mean"}
    for with_3d in (False, True):
        train, validation, test = [
            (np.column_stack((base, extra)) if with_3d else base, target)
            for base, extra, target in parts.values()
        ]
        transform = preprocessor().fit(train[0])
        model = CatBoostRegressor(iterations=600, depth=6, learning_rate=.055, thread_count=4,
                                  random_seed=seed, allow_writing_files=False, verbose=False)
        model.fit(transform.transform(train[0]), train[1],
                  eval_set=(transform.transform(validation[0]), validation[1]),
                  early_stopping_rounds=70)
        prediction = model.predict(transform.transform(test[0]))
        results["2D+3D" if with_3d else "2D"] = evaluate(test[1], prediction)
    filename = "conformer_pilot_strict.json" if args.strict_stereo else "conformer_pilot.json"
    (RESULTS / filename).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(results)


if __name__ == "__main__":
    main()
