import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

from data_pipeline import KEYS, PROCESSED, RESULTS, ROOT, split
from inference import MODELS, Predictor
from training import evaluate, train_baseline


def main():
    RDLogger.DisableLog("rdApp.warning")
    table = pd.read_csv(PROCESSED / "aqsoldb.csv", dtype={key: str for key in KEYS})
    table = table[table.has_carbon].reset_index(drop=True)
    metrics = pd.read_csv(RESULTS / "aqsoldb_metrics.csv")
    assert len(metrics) == 48
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    result = {"metrics_checked": 0, "splits_checked": 0, "inference": []}
    for (method, seed), rows in metrics.groupby(["split", "seed"]):
        directory = ROOT / "weights" / "aqsoldb" / method / str(seed)
        manifest = pd.read_csv(directory / "split.csv", dtype={key: str for key in KEYS})
        pd.testing.assert_frame_equal(manifest, split(table, method, seed))
        result["splits_checked"] += 1
        test = manifest.loc[manifest.partition.eq("test"), "canonical"].tolist()
        for item in rows.itertuples():
            predictions = pd.read_csv(directory / f"{item.model}_predictions.csv",
                                      dtype={"canonical": str})
            assert predictions.canonical.tolist() == test
            for metric, value in evaluate(predictions.actual, predictions.predicted).items():
                assert np.isclose(value, getattr(item, metric), rtol=1e-6, atol=1e-7)
            coverage = predictions.actual.between(predictions.lower, predictions.upper).mean()
            assert np.isclose(coverage, item.coverage)
            result["metrics_checked"] += 1
        if seed == 42:
            predictor = Predictor.aqsol(method, seed)
            assert not predictor.errors, predictor.errors
            smiles = test[0]
            _, full, analogs, similarity = predictor.predict(smiles)
            assert set(full.model) == set(MODELS)
            assert len(analogs) == 5 and analogs.tanimoto.between(0, 1).all()
            assert set(analogs.canonical).issubset(manifest.loc[manifest.partition.eq("train"), "canonical"])
            assert similarity == analogs.tanimoto.max()
            for item in full.itertuples():
                saved = pd.read_csv(directory / f"{item.model}_predictions.csv").predicted.iloc[0]
                assert np.isclose(item.predicted_logS, saved, rtol=1e-5, atol=1e-5)
            result["inference"].append({"split": method, "models": list(full.model), "analogs": len(analogs)})
            if method == "random":
                parts = {p: np.flatnonzero(manifest.partition.eq(p)) for p in manifest.partition.unique()}
                with tempfile.TemporaryDirectory() as temporary:
                    _, _, repeated = train_baseline("CatBoost", table, parts, config, seed, Path(temporary))
                saved = pd.read_csv(directory / "CatBoost_predictions.csv").predicted
                difference = float(np.max(np.abs(saved - repeated)))
                assert difference < 1e-9
                result["catboost_repeat_random_42_max_abs_difference"] = difference
    (RESULTS / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
