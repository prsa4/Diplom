import json

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

from chemistry import parse
from data_pipeline import PROCESSED, ROOT
from inference import (CONSENSUS, CONSENSUS_CALIBRATION, CONSENSUS_MODELS, Predictor,
                       consensus, consensus_signature)
from training import conformal_radius, evaluate


def calibrate():
    torch.set_num_threads(4)
    RDLogger.DisableLog("rdApp.warning")
    alpha = .1
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    catalog = PROCESSED / "aqsoldb.csv"
    targets = pd.read_csv(catalog, usecols=["canonical", "logS"]).set_index("canonical").logS
    output = {"models": list(CONSENSUS_MODELS), "alpha": alpha, "runs": {}}
    records = []
    for split in config["splits"]:
        for seed in config["seeds"]:
            directory = ROOT / "weights" / "aqsoldb" / split / str(seed)
            manifest = pd.read_csv(directory / "split.csv")
            keys = {part: manifest.loc[manifest.partition.eq(part), "canonical"].tolist()
                    for part in ("validation", "calibration", "test")}
            if not manifest.canonical.is_unique or any(not values for values in keys.values()):
                raise ValueError(f"Некорректное разбиение {split}/{seed}.")
            molecules = {part: [parse(smiles) for smiles in smiles_list]
                         for part, smiles_list in keys.items()}
            predictor = Predictor(directory, catalog)
            functions = {name: predictor._load(name) if name == "LightGBM" else predictor.models[name][0]
                         for name in CONSENSUS_MODELS}
            values = {part: {name: function(rows) for name, function in functions.items()}
                      for part, rows in molecules.items()}
            for name in CONSENSUS_MODELS:
                saved = pd.read_csv(directory / f"{name}_predictions.csv")
                if saved.canonical.tolist() != keys["test"] or not np.allclose(
                        saved.actual, targets.loc[keys["test"]], atol=1e-8, rtol=0) or not np.allclose(
                        saved.predicted, values["test"][name], atol=3e-5, rtol=1e-5):
                    raise ValueError(f"Сохранённые прогнозы {name} не соответствуют {split}/{seed}.")
            residuals = abs(consensus(values["calibration"]) - targets.loc[keys["calibration"]].to_numpy())
            radius = conformal_radius(residuals, alpha)
            output["runs"][f"{split}/{seed}"] = {
                "radius": radius, "n": len(residuals), "signature": consensus_signature(directory, catalog),
            }
            for part in ("validation", "test"):
                actual = targets.loc[keys[part]].to_numpy()
                for name, prediction in values[part].items():
                    records.append(dict(split=split, seed=seed, partition=part, model=name,
                                        n=len(actual), **evaluate(actual, prediction)))
                prediction = consensus(values[part])
                coverage = float(np.mean(abs(actual - prediction) <= radius)) if part == "test" else None
                records.append(dict(split=split, seed=seed, partition=part, model=CONSENSUS,
                                    n=len(actual), **evaluate(actual, prediction), coverage=coverage))
            print(f"{split}/{seed} complete", flush=True)

    temporary = CONSENSUS_CALIBRATION.with_suffix(".tmp")
    temporary.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    temporary.replace(CONSENSUS_CALIBRATION)
    pd.DataFrame(records).to_csv(CONSENSUS_CALIBRATION.with_name("consensus_metrics.csv"), index=False)


if __name__ == "__main__":
    calibrate()
