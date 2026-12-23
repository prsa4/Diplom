import argparse
import hashlib
import json
import logging
import platform
from importlib.metadata import version
from pathlib import Path

from catboost import CatBoostRegressor, Pool
import joblib
import numpy as np
import pandas as pd
from rdkit import RDLogger
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from chemistry import DESCRIPTORS, fingerprint, parse, similarities
from data_pipeline import KEYS, PARTS, PROCESSED, ROOT, RESULTS, split

LOG = logging.getLogger(__name__)
BASELINES = ["Mean", "Ridge", "RandomForest", "XGBoost", "LightGBM", "CatBoost"]
NEURAL = ["GNN", "Hybrid"]


def preprocessor(scale=False):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    return make_pipeline(imputer, StandardScaler()) if scale else imputer


def baseline(name, config, seed):
    if name == "Mean":
        return DummyRegressor()
    if name == "Ridge":
        return Ridge(alpha=10.0)
    if name == "RandomForest":
        return RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=config["threads"]
        )
    if name == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.05,
                            random_state=seed, n_jobs=config["threads"])
    if name == "LightGBM":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=500, learning_rate=0.05, min_child_samples=20,
                             random_state=seed, n_jobs=config["threads"], verbosity=-1)
    return CatBoostRegressor(
        **config["catboost"], random_seed=seed, thread_count=config["threads"],
        allow_writing_files=False, verbose=False, loss_function="RMSE"
    )


def conformal_radius(residuals, alpha):
    if not 0 < alpha < 1:
        raise ValueError("alpha должен находиться между нулём и единицей.")
    rank = int(np.ceil((len(residuals) + 1) * (1 - alpha)))
    if rank > len(residuals):
        raise ValueError("Калибровочная выборка слишком мала.")
    return float(np.partition(residuals, rank - 1)[rank - 1])


def evaluate(target, prediction):
    return {
        "mae": mean_absolute_error(target, prediction),
        "rmse": root_mean_squared_error(target, prediction),
        "r2": r2_score(target, prediction),
    }


def train_baseline(name, table, part, config, seed, directory):
    train, val, cal, test = (part[key] for key in PARTS)
    x = table[list(DESCRIPTORS)].to_numpy()
    y = table.logS.to_numpy()
    transform = preprocessor(scale=name == "Ridge")
    transform.fit(x[train])
    x = pd.DataFrame(transform.transform(x), columns=list(DESCRIPTORS))
    model = baseline(name, config, seed)
    if name == "CatBoost":
        model.fit(x.iloc[train], y[train], eval_set=(x.iloc[val], y[val]),
                  early_stopping_rounds=70, use_best_model=True)
    else:
        model.fit(x.iloc[train], y[train])
    joblib.dump({"transform": transform, "model": model, "names": DESCRIPTORS},
                directory / f"{name}.joblib")
    if name == "CatBoost" and seed == config["seeds"][0]:
        values = model.get_feature_importance(Pool(x.iloc[test]), type="ShapValues")
        importance = pd.DataFrame({"feature": DESCRIPTORS, "mean_abs_shap": abs(values[:, :-1]).mean(0)})
        importance.sort_values("mean_abs_shap", ascending=False).to_csv(directory / "shap.csv", index=False)
        model.save_model(str(directory / "CatBoost.cbm"))
    return model.predict(x.iloc[val]), model.predict(x.iloc[cal]), model.predict(x.iloc[test])


def experiment(table, config, method, seed, models, resume, dataset_hash, weight_root=None):
    dataset = config["dataset"]
    directory = (weight_root or ROOT / "weights") / dataset / method / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = split(table, method, seed)
    manifest.to_csv(directory / "split.csv", index=False)
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()
                               + dataset_hash.encode() + method.encode()).hexdigest()
    part = {name: np.flatnonzero(manifest.partition.eq(name)) for name in PARTS}
    LOG.info("%s/%d %s", method, seed, {name: len(i) for name, i in part.items()})
    y = table.logS.to_numpy()
    fps = [fingerprint(parse(s)) for s in table.canonical]
    train_fp = [fps[i] for i in part["train"]]
    test = part["test"]
    nearest = [similarities(fps[i], train_fp).max() for i in test]
    metrics = []
    for name in models:
        LOG.info("%s/%d %s", method, seed, name)
        if name in NEURAL:
            from neural import train_neural
            val, cal, prediction = train_neural(
                name, table, part, config, seed, directory, resume, signature
            )
        else:
            val, cal, prediction = train_baseline(name, table, part, config, seed, directory)
        radius = conformal_radius(abs(cal - y[part["calibration"]]), config["alpha"])
        (directory / f"{name}_interval.json").write_text(
            json.dumps({"radius": radius, "alpha": config["alpha"]}), encoding="utf-8"
        )
        result = {"dataset": dataset, "split": method, "seed": seed, "model": name,
                  "test_n": len(test), **evaluate(y[test], prediction),
                  "val_rmse": root_mean_squared_error(y[part["validation"]], val),
                  "coverage": float(np.mean(abs(y[test] - prediction) <= radius)),
                  "interval_width": 2 * radius}
        metrics.append(result)
        pd.DataFrame({
            "canonical": table.canonical.iloc[test], "actual": y[test],
            "predicted": prediction, "train_similarity": nearest,
            "lower": prediction - radius, "upper": prediction + radius,
        }).to_csv(directory / f"{name}_predictions.csv", index=False)
        LOG.info("%s", result)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--models", nargs="+", choices=BASELINES + NEURAL, default=BASELINES)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-dir", type=Path, help="Сохранить веса и метрики отдельно от исходного эксперимента.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    RDLogger.DisableLog("rdApp.warning")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    source = PROCESSED / f"{config['dataset']}.csv"
    dataset_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    table = pd.read_csv(source, dtype={name: str for name in KEYS}, keep_default_na=False, na_values=[""])
    table = table.loc[table.has_carbon].reset_index(drop=True)
    result_root = args.run_dir or RESULTS
    result_root.mkdir(parents=True, exist_ok=True)
    weight_root = args.run_dir / "weights" if args.run_dir else None
    result_file = result_root / f"{config['dataset']}_metrics.csv"
    for method in config["splits"]:
        for seed in args.seeds or config["seeds"]:
            new = pd.DataFrame(experiment(table, config, method, seed, args.models, args.resume,
                                          dataset_hash, weight_root))
            if result_file.exists():
                old = pd.read_csv(result_file)
                new = pd.concat([old, new], ignore_index=True).drop_duplicates(
                    ["dataset", "split", "seed", "model"], keep="last"
                )
            temporary = result_file.with_suffix(".tmp")
            new.to_csv(temporary, index=False)
            temporary.replace(result_file)
    packages = ["rdkit", "numpy", "pandas", "scikit-learn", "catboost", "matplotlib"]
    packages += [name for name, model in [("xgboost", "XGBoost"), ("lightgbm", "LightGBM"),
                                         ("torch", "GNN"), ("torch-geometric", "GNN")]
                 if model in args.models or model == "GNN" and "Hybrid" in args.models]
    receipt = {"platform": platform.platform(), "python": platform.python_version(),
               "versions": {p: version(p) for p in packages}, "config": config,
               "models": args.models, "seeds": args.seeds or config["seeds"],
               "processed_sha256": dataset_hash}
    name = "_".join(args.models)
    if args.seeds:
        name += "_seeds_" + "_".join(map(str, args.seeds))
    (result_root / f"{config['dataset']}_{name}_run.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
