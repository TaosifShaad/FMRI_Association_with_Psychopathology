"""Evaluate one retained clinical configuration using authorized local inputs."""

import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import svd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

CONFIG = Path(__file__).resolve().parents[1] / "config/retained.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metrics(y, pred):
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    err = pred - y
    mse = np.mean(err**2)
    varied = np.ptp(y) > 0 and np.ptp(pred) > 0
    slope = np.cov(y, pred, ddof=0)[0, 1] / pred.var() if varied else np.nan
    return dict(n=len(y), mse=mse, rmse=np.sqrt(mse), mae=np.abs(err).mean(),
                r2=1-mse/y.var() if y.var() else np.nan,
                pearson=np.corrcoef(y, pred)[0, 1] if varied else np.nan,
                spearman=spearmanr(y, pred).statistic if varied else np.nan,
                bias=err.mean(), predicted_mean=pred.mean(), predicted_sd=pred.std(),
                observed_mean=y.mean(), observed_sd=y.std(), sd_ratio=pred.std()/y.std() if y.std() else np.nan,
                calibration_slope=slope, calibration_intercept=y.mean() - slope * pred.mean())


def standardize(train, held):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    train_fill = imputer.fit_transform(train)
    return scaler.fit_transform(train_fill), scaler.transform(imputer.transform(held))


def project(a, b, maximum):
    # Archived solver, fit_transform convention and numerical-rank cutoff.
    count = min(maximum, min(a.shape) - 1)
    if count < 1:
        return a[:, :0], b[:, :0], 0
    pca = PCA(n_components=count, svd_solver="full", whiten=False)
    # A fully constant training design has rank zero and cannot enter the grid.
    if not np.any(a != a[0]):
        return a[:, :0], b[:, :0], 0
    x, z = pca.fit_transform(a), pca.transform(b)
    sv = pca.singular_values_
    rank = int(np.count_nonzero(sv > sv.max() * max(a.shape) * np.finfo(float).eps))
    return x, z, rank


def roster_key(participants):
    return hashlib.sha256("\n".join(sorted(participants)).encode()).hexdigest()


def ridge_path(x,z,y,alphas):
    """Intercept is unpenalized. Reuse the centered SVD across penalties."""
    center = x.mean(0)
    u,d,v = svd(x-center,full_matrices=False,check_finite=False)
    outcome = y-y.mean()
    weights = d[:,None] * (u.T@outcome)[:,None] / (d[:,None]**2+np.asarray(alphas))
    return (z-center)@v.T@weights+y.mean()


def read_table(path, columns):
    return pd.read_csv(path, sep="\t", usecols=columns, float_precision="round_trip",
                       dtype={"participant_id": str})


def read_features(path, blocks, roster, labels):
    columns = ["participant_id", "representation", "parcel_index", "parcel",
               "voxel_count", "spatial_mean", "spatial_rms"]
    names = ["spatial_mean", "spatial_rms"]
    if blocks[0].startswith("gradient_"):
        names = ["gradient_mean", "gradient_rms"]
        columns = columns[:-2] + names
    frame = read_table(path, columns)
    frame = frame[frame.participant_id.isin(roster) & frame.representation.isin(blocks)]
    require(not frame.duplicated(columns[:3]).any(), "Duplicate participant, representation or parcel")
    require(frame.parcel_index.map(dict(enumerate(labels, 1))).eq(frame.parcel).all(),
            "Parcel order does not match the supplied atlas")
    output = {}
    for block in blocks:
        group = frame[frame.representation == block].sort_values(["participant_id", "parcel_index"])
        counts = group.groupby("participant_id").size()
        require(set(counts.index) == set(roster) and counts.eq(63).all(),
                f"Missing participant or parcel for {block}")
        values = group[names].to_numpy(float)
        voxels = group.voxel_count.to_numpy(float)
        require(np.isfinite(voxels).all() and (voxels >= 0).all()
                and (voxels == np.floor(voxels)).all()
                and np.array_equal(np.isnan(values), np.broadcast_to(voxels[:, None] == 0, values.shape))
                and np.isfinite(values[~np.isnan(values)]).all()
                and (values[~np.isnan(values)] >= 0).all(), f"Invalid values or support in {block}")
        output[block] = values.reshape(len(roster), 126)
    return output


def folds_for_roster(document, development, roster):
    """Preserve training and validation order when projecting the archived folds."""
    indices = {pid: i for i, pid in enumerate(roster)}

    def partition(fold, parent):
        tr, va = fold["train"], fold["val"] if "val" in fold else fold["valid"]
        a, b = set(tr), set(va)
        require(len(a) == len(tr) and len(b) == len(va) and not a & b and a | b == parent,
                "Invalid original fold membership")
        x = np.asarray([indices[p] for p in tr if p in indices], dtype=int)
        z = np.asarray([indices[p] for p in va if p in indices], dtype=int)
        require(x.size > 0 and z.size > 0, "Empty projected fold")
        return x, z, a

    folds = document["folds"]
    require(len(folds) == 5, "Expected five outer folds")
    outer_seen = Counter()
    result = []
    for outer in folds:
        tr, va, parent = partition(outer, set(development))
        outer_seen.update(va)
        require(len(outer["inner"]) == 4, "Expected four inner folds")
        inner = [partition(fold, parent)[:2] for fold in outer["inner"]]
        require(Counter(i for _, z in inner for i in z) == Counter(tr),
                "Projected inner validation does not partition outer training")
        result.append(((tr, va), inner))
    require(outer_seen == Counter(range(len(roster))), "Outer validation does not partition the roster")
    return result


def metadata_design(metadata, columns, train, held):
    left, right = [], []
    for name in columns:
        series = metadata[name]
        if name in {"age", "bmi"}:
            values = pd.to_numeric(series, errors="raise").to_numpy(float)
            require(not np.isinf(values).any(), f"Invalid {name}")
            missing = np.isnan(values)
            observed = values[train][~missing[train]]
            require(observed.size > 0, f"All training values missing for {name}")
            filled = np.where(missing, np.median(observed), values)
            sigma = filled[train].std()
            require(sigma > 0, f"Zero training variance for {name}")
            normalized = (filled - filled[train].mean()) / sigma
            left.append(normalized[train])
            right.append(normalized[held])
            if missing[train].any():
                left.append(missing[train].astype(float))
                right.append(missing[held].astype(float))
        else:
            values = series.fillna("Missing").to_numpy()
            counts = Counter(values[train])
            for level in sorted(counts, key=lambda k: (-counts[k], k))[1:]:
                coded = (values == level).astype(float)
                left.append(coded[train])
                right.append(coded[held])
    return (np.column_stack(left) if left else np.empty((len(train), 0)),
            np.column_stack(right) if right else np.empty((len(held), 0)))


def design_matrix(blocks, values):
    if blocks[0] == "gradient_movie":
        return values["gradient_movie"] - values["gradient_rest"]
    if blocks == ["movie_psc_sd", "rest_psc_sd"]:
        return np.abs(values["movie_psc_sd"] - values["rest_psc_sd"])
    if blocks[-1] == "whole_rest":
        return np.column_stack([values[name] - values["whole_rest"] for name in blocks[:-1]])
    return np.column_stack([values[name] for name in blocks])


def candidates(config, method):
    if method == "m8":
        return list(product(config["separate_imaging"], config["separate_metadata"]))
    if method == "catboost":
        cb = config["catboost"]
        return list(product(cb["depth"], cb["iterations"], cb["l2_leaf_reg"]))
    dimensions = [8] if method == "standardized" else config["components"]
    alphas = config["extended_alphas"] if method in {"dem7", "age"} else config["ridge_alphas"]
    return list(product(dimensions, alphas))


def evaluate_candidates(matrix, metadata, y, train, held, spec, config, grid, outer=False):
    method = spec["method"]
    fixed_width = method in {"standardized", "m8", "catboost"}
    maximum = (64 if method == "catboost" or method == "age" else 8) if fixed_width or method == "age" else max(n for n, _ in grid)
    a, b = standardize(matrix[train], matrix[held])
    x, z, rank = project(a, b, maximum)
    if method in {"standardized", "m8"}:
        require(rank >= 8, "Standardized PCA requires eight training components")
        if method == "standardized":
            scaler = StandardScaler().fit(x)
            x, z = scaler.transform(x), scaler.transform(z)
        else:
            mu, sigma = x.mean(0), x.std(0)
            x, z = (x - mu) / sigma, (z - mu) / sigma
    if method == "dem7":
        sex = metadata.sex.map({"Female": 0., "Male": 1.}).to_numpy()
        require(np.isfinite(sex).all(), "DEM7 requires Female/Male coding for the complete roster")
        m, mz = sex[train, None], sex[held, None]
    elif method in {"age", "m8"}:
        m, mz = metadata_design(metadata, spec["metadata"], train, held)
    if method == "catboost":
        from catboost import CatBoostRegressor, Pool
        cb = config["catboost"]
        if rank < 8:
            return np.full((len(held), len(grid)), np.nan)
        columns = [f"x{i}" for i in range(8)]
        left = Pool(pd.DataFrame(x[:, :8], columns=columns), y[train])
        right = Pool(pd.DataFrame(z[:, :8], columns=columns))
        def predict(choice):
            depth, iterations, l2 = choice
            model = CatBoostRegressor(loss_function="RMSE", learning_rate=cb["learning_rate"],
                                      depth=depth, iterations=iterations, l2_leaf_reg=l2,
                                      random_seed=cb["random_seed"], thread_count=1,
                                      allow_writing_files=False, verbose=False)
            return model.fit(left).predict(right)
    elif method == "m8":
        def predict(choice):
            a, b = np.sqrt(choice)
            return ridge_path(np.c_[x/a, m/b], np.c_[z/a, mz/b], y[train], [1.])[:, 0]
    else:
        def predict(choice):
            n, alpha = choice
            if n > rank:
                return np.full(len(held), np.nan)
            left, right = x[:, :n], z[:, :n]
            if method in {"dem7", "age"}:
                return ridge_path(np.c_[left, m], np.c_[right, mz], y[train], [alpha])[:, 0]
            return Ridge(alpha=alpha).fit(left, y[train]).predict(right)
    return np.column_stack([predict(choice) for choice in grid])


def evaluate(matrix, metadata, y, folds, spec, config):
    grid = candidates(config, spec["method"])
    out = np.full(len(y), np.nan)
    outer_index = np.zeros(len(y), dtype=int)
    selected = []
    for number, ((train, held), inner) in enumerate(folds, 1):
        losses = np.zeros(len(grid))
        for tr, va in inner:
            predictions = evaluate_candidates(matrix, metadata, y, tr, va, spec, config, grid)
            losses += np.nan_to_num(((predictions - y[va, None])**2).sum(0), nan=np.inf)
        require(np.isfinite(losses).any(), f"No eligible candidates for outer fold {number}")
        choice = grid[int(np.argmin(losses))]
        out[held] = evaluate_candidates(matrix, metadata, y, train, held, spec, config, [choice], outer=True)[:, 0]
        outer_index[held] = number
        selected.append(list(choice))
    require(np.isfinite(out).all() and (outer_index > 0).all(), "Incomplete or nonfinite out-of-fold predictions")
    return out, outer_index, selected


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_replay(path, paths, configuration, roster, y, prediction, folds, selected, summary):
    reference = json.loads(path.read_text())
    require(reference["configuration"] == configuration, "Historical scientific configuration differs")
    require(reference["roster_sha256"] == roster_key(roster)
            and reference["input_sha256"] == {k: file_sha(p) for k, p in paths.items()},
            "Historical feature, cohort, target or fold identity differs")
    prediction_file = path.parent / reference["predictions"]
    require(file_sha(prediction_file) == reference["predictions_sha256"], "Historical prediction file changed")
    saved = read_table(prediction_file, ["participant_id", "outer_fold", "observed", "predicted"])
    saved = saved.sort_values("participant_id")
    require(saved.participant_id.tolist() == roster and np.array_equal(saved.outer_fold, folds)
            and np.array_equal(saved.observed, y) and np.allclose(saved.predicted, prediction, atol=1e-8, rtol=0)
            and reference["selected"] == selected, "Historical prediction or selection mismatch")
    expected = reference["metrics"]
    require({"n", "r2", "mse", "mae", "rmse"} <= expected.keys()
            and all(np.isclose(summary[k], value, atol=1e-8, rtol=0) for k, value in expected.items()),
            "Historical aggregate metrics differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    config = json.loads(CONFIG.read_text())
    parser.add_argument("--model", required=True, choices=config["models"])
    for name in ("features", "targets", "cohort", "folds", "atlas-plan", "metadata", "replay"):
        parser.add_argument("--" + name, type=Path, required=name in {"features", "targets", "cohort", "folds", "atlas-plan"})
    args = parser.parse_args()
    spec = config["models"][args.model]
    cohort = json.loads(args.cohort.read_text())
    development = cohort["development"]
    require(len(development) == len(set(development)) == 449, "Expected the frozen 449 development participants")
    roster = sorted(cohort["emotion_broad"] if spec["n"] == 425 else development)
    require(len(roster) == len(set(roster)) == spec["n"] and set(roster) <= set(development)
            and roster_key(roster) == spec["roster_sha256"], "Retained model roster differs")
    labels = json.loads(args.atlas_plan.read_text())["atlas_labels"]
    require(len(labels) == len(set(labels)) == 63, "Expected ordered atlas labels for 63 parcels")
    matrix = design_matrix(spec["blocks"], read_features(args.features, spec["blocks"], roster, labels))
    target = spec["target_column"]
    def aligned(path, columns):
        table = read_table(path, ["participant_id", *columns])
        table = table[table.participant_id.isin(roster)].set_index("participant_id", verify_integrity=True)
        require(set(table.index) == set(roster), "Incomplete coverage in local input table")
        return table.reindex(roster)
    y = aligned(args.targets, [target])[target].to_numpy(float)
    require(np.isfinite(y).all(), "Nonfinite target value")
    if spec["metadata"] and args.metadata is None:
        parser.error("--metadata is required for the selected model")
    metadata = aligned(args.metadata, spec["metadata"]) if spec["metadata"] else None
    folds = folds_for_roster(json.loads(args.folds.read_text()), development, roster)
    prediction, outer, selected = evaluate(matrix, metadata, y, folds, spec, config)
    summary = {k: float(v) if np.isfinite(v) else None for k, v in metrics(y, prediction).items()}
    if args.replay:
        paths = {k: getattr(args, k) for k in ("features", "targets", "cohort", "folds", "atlas_plan")}
        if spec["metadata"]:
            paths["metadata"] = args.metadata
        check_replay(args.replay, paths, {"model": args.model, "specification": spec,
                                        "settings": {k: v for k, v in config.items() if k != "models"}},
                     roster, y, prediction, outer, selected, summary)
    print(json.dumps(dict(model=args.model, metrics=summary, selected=selected,
                          historical_replay_verified=bool(args.replay)), allow_nan=False))


if __name__ == "__main__":
    main()
