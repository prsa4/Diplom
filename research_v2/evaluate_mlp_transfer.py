import json

import joblib
import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

from chemistry import descriptors, parse
from data_pipeline import ROOT
from mlp_baseline import OUTPUT, SETTINGS, WEIGHTS, network, predict
from training import evaluate


def main():
    torch.set_num_threads(2)
    RDLogger.DisableLog("rdApp.warning")
    receipt = json.loads((OUTPUT / "protocol.json").read_text(encoding="utf-8"))
    assert receipt["settings"] == SETTINGS
    internal = pd.read_csv(OUTPUT / "metrics.csv")
    bigsol = pd.read_csv(ROOT / "experiments/bigsol_aqueous_panel/predictions.csv")
    ochem = pd.read_csv(ROOT / "weights/recheck/ochem_external_manifest.csv").rename(columns={"logS": "actual"})
    datasets = {"BigSolDB": bigsol, "OChemUnseen": ochem}
    features = {s: descriptors(parse(s)) for s in set(bigsol.canonical) | set(ochem.canonical)}
    records, predictions = [], []
    for split in ("random", "scaffold"):
        directory = WEIGHTS / split / "42"
        model = network()
        model.load_state_dict(torch.load(directory / "MLP.pt", map_location="cpu", weights_only=True))
        transform = joblib.load(directory / "transform.joblib")
        radius = float(internal.query("split == @split and seed == 42 and model == 'MLP'").iloc[0].radius)
        for dataset, frame in datasets.items():
            frame = frame[frame.split.eq(split)] if dataset == "BigSolDB" else frame
            x = transform.transform(np.asarray([features[s] for s in frame.canonical])).astype("float32")
            estimate = predict(model, torch.from_numpy(x))
            result = frame[["canonical", "actual"]].assign(dataset=dataset, split=split, predicted=estimate)
            result["covered"] = (result.actual - result.predicted).abs().le(radius)
            predictions.append(result)
            records.append(dict(dataset=dataset, split=split, seed=42, n=len(result),
                                **evaluate(result.actual, result.predicted), coverage=result.covered.mean()))
    pd.DataFrame(records).to_csv(OUTPUT / "external_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(OUTPUT / "external_predictions.csv", index=False)


if __name__ == "__main__":
    main()
