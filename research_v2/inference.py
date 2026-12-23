import argparse
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from chemistry import descriptors, fingerprint, parse, similarities
from data_pipeline import PROCESSED, ROOT

MODELS = ("CatBoost", "GNN", "Hybrid")
CONSENSUS_MODELS = ("CatBoost", "LightGBM", "Hybrid")
CONSENSUS = "Consensus"
CONSENSUS_CALIBRATION = ROOT / "experiments" / "consensus_calibration.json"
CONSENSUS_FILES = ("split.csv", "CatBoost.joblib", "LightGBM.joblib",
                   "Hybrid.pt", "Hybrid_transform.joblib")


def consensus(values):
    return np.mean(np.stack([values[name] for name in CONSENSUS_MODELS]), axis=0)


def consensus_signature(directory, catalog_path):
    paths = [directory / name for name in CONSENSUS_FILES] + [catalog_path]
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


class Predictor:
    def __init__(self, directory, catalog_path, include_consensus=False):
        self.directory = directory
        split = pd.read_csv(directory / "split.csv")
        train = split.loc[split.partition.eq("train"), ["canonical"]]
        catalog = pd.read_csv(catalog_path, usecols=["canonical", "logS", "source_id"])
        self.catalog = train.merge(catalog, on="canonical", validate="one_to_one")
        if len(self.catalog) != len(train) or self.catalog.empty:
            raise ValueError("Каталог и разбиение не согласованы.")
        self.index = [fingerprint(parse(s)) for s in self.catalog.canonical]
        self.models = {}
        self.errors = {}
        self.consensus_radius = None
        names = (*MODELS, "LightGBM") if include_consensus else MODELS
        for name in names:
            try:
                interval = json.loads((directory / f"{name}_interval.json").read_text(encoding="utf-8"))
                self.models[name] = (self._load(name), float(interval["radius"]))
            except (OSError, ValueError, ImportError, RuntimeError, KeyError) as error:
                self.errors[name] = str(error)
        if include_consensus:
            try:
                self.consensus_radius = self._consensus_radius(catalog_path)
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.errors[CONSENSUS] = str(error)

    @classmethod
    def aqsol(cls, method="random", seed=42, include_consensus=False):
        return cls(ROOT / "weights" / "aqsoldb" / method / str(seed), PROCESSED / "aqsoldb.csv",
                   include_consensus=include_consensus)

    def _consensus_radius(self, catalog_path):
        if any(name not in self.models for name in CONSENSUS_MODELS):
            raise ValueError("Для общего прогноза нужны CatBoost, LightGBM и Hybrid.")
        stored = json.loads(CONSENSUS_CALIBRATION.read_text(encoding="utf-8"))
        key = f"{self.directory.parent.name}/{self.directory.name}"
        record = stored["runs"][key]
        if (stored["models"] != list(CONSENSUS_MODELS) or stored["alpha"] != 0.1
                or record["signature"] != consensus_signature(self.directory, catalog_path)):
            raise ValueError("Калибровка общего прогноза не соответствует текущим весам или разбиению.")
        radius = float(record["radius"])
        if not np.isfinite(radius) or radius < 0:
            raise ValueError("Некорректный радиус интервала общего прогноза.")
        return radius

    def _load(self, name):
        if name in ("CatBoost", "LightGBM"):
            state = joblib.load(self.directory / f"{name}.joblib")

            def tabular(mols):
                values = state["transform"].transform([descriptors(m) for m in mols])
                return state["model"].predict(pd.DataFrame(values, columns=list(state["names"])))

            return tabular
        import torch
        from torch_geometric.loader import DataLoader
        from neural import SolubilityNetwork, graph, predict

        state = torch.load(self.directory / f"{name}.pt", map_location="cpu", weights_only=True)
        model = SolubilityNetwork(**state["architecture"])
        model.load_state_dict(state["model"])
        transform = joblib.load(self.directory / "Hybrid_transform.joblib") if name == "Hybrid" else None

        def neural(mols):
            graphs = [graph(mol) for mol in mols]
            if transform is not None:
                values = transform.transform([descriptors(mol) for mol in mols])
                for item, value in zip(graphs, values):
                    item.desc = torch.tensor([value.tolist()], dtype=torch.float32)
            return predict(model, DataLoader(graphs, batch_size=32), "cpu")

        return neural

    def predict(self, smiles, count=5):
        query = parse(smiles)
        scores = similarities(fingerprint(query), self.index)
        order = (-scores).argsort(kind="stable")[:count]
        matches = self.catalog.iloc[order].copy()
        matches = matches.rename(columns={"logS": "experimental_logS"})
        matches["tanimoto"] = scores[order]
        mols = [query, *[parse(s) for s in matches.canonical]]
        predictions, estimates = [], {}
        for name, (predictor, radius) in self.models.items():
            estimates[name] = predictor(mols)
            target = float(estimates[name][0])
            predictions.append({"model": name, "predicted_logS": target,
                                "lower_90": target - radius, "upper_90": target + radius})
            matches[f"{name}_predicted_logS"] = estimates[name][1:]
        if self.consensus_radius is not None:
            combined = consensus(estimates)
            target = float(combined[0])
            predictions.insert(0, {"model": CONSENSUS, "predicted_logS": target,
                                   "lower_90": target - self.consensus_radius,
                                   "upper_90": target + self.consensus_radius})
            matches[f"{CONSENSUS}_predicted_logS"] = combined[1:]
        return query, pd.DataFrame(predictions), matches, float(scores.max())


def main():
    parser = argparse.ArgumentParser(description="Прогноз водной растворимости (logS) по SMILES.")
    parser.add_argument("smiles", help="SMILES молекулы")
    parser.add_argument("--split", choices=("scaffold", "random"), default="scaffold")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--analogs", action="store_true", help="Вывести пять похожих молекул")
    args = parser.parse_args()

    try:
        parse(args.smiles)
        predictor = Predictor.aqsol(args.split, args.seed, include_consensus=True)
        if predictor.errors:
            parser.exit(1, "\n".join(f"{name}: {reason}" for name, reason in predictor.errors.items()) + "\n")
        _, estimates, analogs, _ = predictor.predict(args.smiles)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(estimates.to_string(index=False))
    if args.analogs:
        print(analogs.to_string(index=False))


if __name__ == "__main__":
    main()
