"""Reproducible grouped-validation analysis for the oxidation dataset."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, cross_val_predict
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "alloy_oxidation_886_202406.csv"
OUTPUT_DIR = ROOT / "analysis_results"

ELEMENTS = ["Al", "Cr", "Hf", "Mo", "Nb", "Si", "Ta", "Ti", "V", "W", "Zr"]


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Build composition and oxidation-condition features without target leakage."""
    features = data[ELEMENTS].copy()
    temperature_k = data["temperature"] + 273.15
    features["temperature_c"] = data["temperature"]
    features["inverse_temperature_k"] = 1.0 / temperature_k
    features["log_time_h"] = np.log(data["time"])
    features["temperature_log_time"] = data["temperature"] * features["log_time_h"]
    features["protective_group"] = data["Al"] + data["Cr"] + data["Si"]
    features["volatile_group"] = data["Mo"] + data["V"]
    features["refractory_group"] = data["Nb"] + data["Ta"] + data["W"] + data["Zr"]
    return features


def validate_dataset(data: pd.DataFrame) -> dict[str, object]:
    """Return audit facts used to guard the analysis assumptions."""
    composition_sum = data[ELEMENTS].sum(axis=1)
    return {
        "rows": int(len(data)),
        "unique_alloys": int(data["Alloy_ID"].nunique()),
        "unique_sources": int(data["source"].nunique()),
        "exact_duplicate_rows": int(data.duplicated().sum()),
        "missing_values": int(data.isna().sum().sum()),
        "composition_sum_min": float(composition_sum.min()),
        "composition_sum_max": float(composition_sum.max()),
        "target_min": float(data["specific_mass_change"].min()),
        "target_median": float(data["specific_mass_change"].median()),
        "target_max": float(data["specific_mass_change"].max()),
        "temperature_min": int(data["temperature"].min()),
        "temperature_max": int(data["temperature"].max()),
        "time_min": int(data["time"].min()),
        "time_max": int(data["time"].max()),
    }


def make_models() -> dict[str, object]:
    return {
        "ridge": make_pipeline(
            StandardScaler(),
            Ridge(alpha=10.0),
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }


def evaluate_predictions(
    y_log: pd.Series,
    predictions: np.ndarray,
    split_name: str,
    model_name: str,
) -> dict[str, object]:
    y_true = np.asarray(y_log)
    y_pred = np.asarray(predictions)
    original_true = np.power(10.0, y_true)
    original_pred = np.power(10.0, y_pred)
    return {
        "validation": split_name,
        "model": model_name,
        "mae_log10": float(mean_absolute_error(y_true, y_pred)),
        "rmse_log10": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2_log10": float(r2_score(y_true, y_pred)),
        "mae_original": float(mean_absolute_error(original_true, original_pred)),
        "rmse_original": float(np.sqrt(mean_squared_error(original_true, original_pred))),
        "n": int(len(y_true)),
    }


def run_validation(
    features: pd.DataFrame,
    y_log: pd.Series,
    groups: pd.Series | None,
    split_name: str,
) -> tuple[list[dict[str, object]], pd.DataFrame]:
    if groups is None:
        splitter = KFold(n_splits=5, shuffle=True, random_state=42)
    else:
        splitter = GroupKFold(n_splits=5)

    all_results: list[dict[str, object]] = []
    predictions = pd.DataFrame(index=features.index)

    for model_name, model in make_models().items():
        if groups is None:
            predicted = cross_val_predict(
                model,
                features,
                y_log,
                cv=splitter,
                n_jobs=1,
            )
        else:
            predicted = cross_val_predict(
                model,
                features,
                y_log,
                groups=groups,
                cv=splitter,
                n_jobs=1,
            )
        predictions[model_name] = predicted
        all_results.append(evaluate_predictions(y_log, predicted, split_name, model_name))

    return all_results, predictions


def run_extra_trees_diagnostics(
    features: pd.DataFrame,
    y_log: pd.Series,
    data: pd.DataFrame,
) -> None:
    """Estimate source-grouped uncertainty and feature importance."""
    splitter = GroupKFold(n_splits=5)
    model = ExtraTreesRegressor(
        n_estimators=400,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    predictions = np.empty(len(data))
    importances = []

    for train_index, test_index in splitter.split(features, y_log, data["source"]):
        fitted = clone(model).fit(features.iloc[train_index], y_log.iloc[train_index])
        predictions[test_index] = fitted.predict(features.iloc[test_index])
        importances.append(fitted.feature_importances_)

    absolute_residual = np.abs(np.asarray(y_log) - predictions)
    diagnostics = pd.DataFrame(
        {
            "Alloy_ID": data["Alloy_ID"],
            "source": data["source"],
            "temperature": data["temperature"],
            "time": data["time"],
            "target_log10": y_log,
            "prediction_log10": predictions,
            "absolute_residual_log10": absolute_residual,
        }
    )
    diagnostics.to_csv(OUTPUT_DIR / "source_grouped_diagnostics.csv", index=False)

    importance_table = pd.DataFrame(
        {
            "feature": features.columns,
            "mean_importance": np.mean(importances, axis=0),
            "std_importance": np.std(importances, axis=0),
        }
    ).sort_values("mean_importance", ascending=False)
    importance_table.to_csv(OUTPUT_DIR / "source_grouped_feature_importance.csv", index=False)

    source_errors = (
        diagnostics.groupby("source")
        .agg(
            n=("absolute_residual_log10", "size"),
            mae_log10=("absolute_residual_log10", "mean"),
            median_abs_error_log10=("absolute_residual_log10", "median"),
        )
        .sort_values("mae_log10", ascending=False)
    )
    source_errors.to_csv(OUTPUT_DIR / "source_grouped_errors_by_source.csv")

    uncertainty = {
        "oof_absolute_residual_90pct_quantile_log10": float(
            np.quantile(absolute_residual, 0.90)
        ),
        "oof_absolute_residual_95pct_quantile_log10": float(
            np.quantile(absolute_residual, 0.95)
        ),
        "interpretation": (
            "Descriptive quantiles of source-grouped out-of-fold absolute residuals; "
            "not calibrated prediction intervals."
        ),
    }
    with (OUTPUT_DIR / "source_grouped_uncertainty.json").open("w", encoding="utf-8") as handle:
        json.dump(uncertainty, handle, indent=2)

    print("\nSource-grouped ExtraTrees feature importance:")
    print(importance_table.head(15).to_string(index=False))
    print("\nSource-grouped uncertainty:")
    print(json.dumps(uncertainty, indent=2))


def analyze_kinetics(data: pd.DataFrame) -> None:
    """Fit empirical log(delta-mass) versus log(time) within each source/alloy/temperature."""
    kinetic_rows = []
    # Keep independent literature protocols separate: pooling equal compositions
    # across papers can combine incompatible mass-change baselines and time series.
    group_columns = ["source", "Alloy_ID", "temperature"]
    for (source, alloy_id, temperature), group in data.groupby(group_columns):
        if len(group) < 3 or group["time"].nunique() < 3:
            continue
        x = np.log(group["time"].to_numpy(dtype=float))
        y = np.log(group["specific_mass_change"].to_numpy(dtype=float))
        slope, intercept = np.polyfit(x, y, 1)
        fitted = intercept + slope * x
        residual_sum = np.sum((y - fitted) ** 2)
        total_sum = np.sum((y - y.mean()) ** 2)
        r2 = 1.0 - residual_sum / total_sum if total_sum else np.nan
        kinetic_rows.append(
            {
                "source": source,
                "Alloy_ID": alloy_id,
                "temperature": temperature,
                "n_points": len(group),
                "kinetic_exponent_n": slope,
                "kinetic_log_intercept": intercept,
                "kinetic_r2": r2,
            }
        )

    kinetics = pd.DataFrame(kinetic_rows)
    kinetics.to_csv(OUTPUT_DIR / "kinetic_exponents.csv", index=False)
    if kinetics.empty:
        return

    exponent_temperature = spearmanr(
        kinetics["kinetic_exponent_n"], kinetics["temperature"]
    )
    summary = {
        "groups_with_at_least_3_time_points": int(len(kinetics)),
        "median_kinetic_exponent_n": float(kinetics["kinetic_exponent_n"].median()),
        "kinetic_exponent_n_25pct": float(kinetics["kinetic_exponent_n"].quantile(0.25)),
        "kinetic_exponent_n_75pct": float(kinetics["kinetic_exponent_n"].quantile(0.75)),
        "fraction_with_r2_above_0.8": float((kinetics["kinetic_r2"] > 0.8).mean()),
        "spearman_n_vs_temperature": float(exponent_temperature.statistic),
        "spearman_n_vs_temperature_pvalue": float(exponent_temperature.pvalue),
    }
    with (OUTPUT_DIR / "kinetic_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print("\nKinetic exponent summary:")
    print(json.dumps(summary, indent=2))


def model_kinetic_exponents(data: pd.DataFrame) -> None:
    """Test whether composition and temperature explain fitted kinetic exponents."""
    kinetics = pd.read_csv(OUTPUT_DIR / "kinetic_exponents.csv")
    if kinetics.empty:
        return
    composition = data.groupby("Alloy_ID", as_index=False)[ELEMENTS].first()
    kinetic_data = kinetics.merge(composition, on="Alloy_ID", how="left")
    kinetic_features = kinetic_data[ELEMENTS].copy()
    kinetic_features["temperature_c"] = kinetic_data["temperature"]
    kinetic_features["inverse_temperature_k"] = 1.0 / (
        kinetic_data["temperature"] + 273.15
    )
    target = kinetic_data["kinetic_exponent_n"]
    splitter = GroupKFold(n_splits=5)
    model = ExtraTreesRegressor(
        n_estimators=400,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    prediction = cross_val_predict(
        model,
        kinetic_features,
        target,
        groups=kinetic_data["Alloy_ID"],
        cv=splitter,
        n_jobs=1,
    )
    result = {
        "n_groups": int(len(kinetic_data)),
        "mae_n": float(mean_absolute_error(target, prediction)),
        "rmse_n": float(np.sqrt(mean_squared_error(target, prediction))),
        "r2_n": float(r2_score(target, prediction)),
    }
    kinetic_data["predicted_n"] = prediction
    kinetic_data.to_csv(OUTPUT_DIR / "kinetic_exponent_predictions.csv", index=False)
    with (OUTPUT_DIR / "kinetic_exponent_model_metrics.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(result, handle, indent=2)
    print("\nGrouped kinetic-exponent model:")
    print(json.dumps(result, indent=2))


def compare_feature_variants(data: pd.DataFrame, y_log: pd.Series) -> None:
    """Test whether source-grouped performance depends on engineered feature groups."""
    full_features = build_features(data)
    variants = {
        "composition_only": full_features[ELEMENTS],
        "composition_conditions": full_features[
            ELEMENTS + ["temperature_c", "log_time_h", "inverse_temperature_k"]
        ],
        "composition_conditions_groups": full_features,
    }
    rows = []
    for variant_name, features in variants.items():
        splitter = GroupKFold(n_splits=5)
        model = ExtraTreesRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        prediction = cross_val_predict(
            model,
            features,
            y_log,
            groups=data["source"],
            cv=splitter,
            n_jobs=1,
        )
        rows.append(
            {
                "feature_variant": variant_name,
                "mae_log10": mean_absolute_error(y_log, prediction),
                "rmse_log10": np.sqrt(mean_squared_error(y_log, prediction)),
                "r2_log10": r2_score(y_log, prediction),
            }
        )

    variant_table = pd.DataFrame(rows)
    variant_table.to_csv(OUTPUT_DIR / "source_grouped_feature_variants.csv", index=False)
    print("\nSource-grouped feature variant comparison:")
    print(variant_table.to_string(index=False))


def build_clr_features(data: pd.DataFrame) -> pd.DataFrame:
    """Apply a small pseudocount and centered log-ratio transform to composition."""
    composition = data[ELEMENTS].to_numpy(dtype=float) + 0.01
    composition = composition / composition.sum(axis=1, keepdims=True)
    log_composition = np.log(composition)
    clr = log_composition - log_composition.mean(axis=1, keepdims=True)
    clr_features = pd.DataFrame(
        clr,
        columns=[f"clr_{element}" for element in ELEMENTS],
        index=data.index,
    )
    conditions = build_features(data)[
        ["temperature_c", "log_time_h", "inverse_temperature_k"]
    ]
    return pd.concat([clr_features, conditions], axis=1)


def compare_composition_transforms(data: pd.DataFrame, y_log: pd.Series) -> None:
    """Compare raw composition and CLR composition under source-grouped validation."""
    raw_features = build_features(data)[
        ELEMENTS + ["temperature_c", "log_time_h", "inverse_temperature_k"]
    ]
    clr_features = build_clr_features(data)
    rows = []
    for name, features in [("raw_composition", raw_features), ("clr_composition", clr_features)]:
        model = ExtraTreesRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        prediction = cross_val_predict(
            model,
            features,
            y_log,
            groups=data["source"],
            cv=GroupKFold(n_splits=5),
            n_jobs=1,
        )
        rows.append(
            {
                "composition_transform": name,
                "mae_log10": mean_absolute_error(y_log, prediction),
                "rmse_log10": np.sqrt(mean_squared_error(y_log, prediction)),
                "r2_log10": r2_score(y_log, prediction),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_DIR / "source_grouped_composition_transforms.csv", index=False)
    print("\nSource-grouped composition transform comparison:")
    print(result.to_string(index=False))


def repeated_source_grouped_holdout(
    features: pd.DataFrame, y_log: pd.Series, data: pd.DataFrame
) -> None:
    """Describe split-to-split variability across overlapping source-level holdouts."""
    splitter = GroupShuffleSplit(n_splits=20, test_size=0.20, random_state=42)
    scores = []
    for split_id, (train_index, test_index) in enumerate(
        splitter.split(features, y_log, groups=data["source"])
    ):
        model = ExtraTreesRegressor(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=split_id,
            n_jobs=-1,
        )
        model.fit(features.iloc[train_index], y_log.iloc[train_index])
        prediction = model.predict(features.iloc[test_index])
        scores.append(
            {
                "split": split_id,
                "mae_log10": mean_absolute_error(y_log.iloc[test_index], prediction),
                "rmse_log10": np.sqrt(
                    mean_squared_error(y_log.iloc[test_index], prediction)
                ),
                "r2_log10": r2_score(y_log.iloc[test_index], prediction),
                "test_rows": len(test_index),
                "test_sources": data.iloc[test_index]["source"].nunique(),
            }
        )
    result = pd.DataFrame(scores)
    result.to_csv(OUTPUT_DIR / "source_grouped_bootstrap_scores.csv", index=False)
    summary = result[["mae_log10", "rmse_log10", "r2_log10"]].agg(
        ["mean", "std", "min", "max"]
    )
    summary.to_csv(OUTPUT_DIR / "source_grouped_bootstrap_summary.csv")
    print("\nRepeated source-split validation summary:")
    print(summary.to_string())


def source_grouped_permutation_importance(
    features: pd.DataFrame, y_log: pd.Series, data: pd.DataFrame
) -> None:
    """Estimate test-set permutation importance across source-grouped folds."""
    model = ExtraTreesRegressor(
        n_estimators=400,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    fold_importances = []
    for train_index, test_index in GroupKFold(n_splits=5).split(
        features, y_log, groups=data["source"]
    ):
        model.fit(features.iloc[train_index], y_log.iloc[train_index])
        permutation = permutation_importance(
            model,
            features.iloc[test_index],
            y_log.iloc[test_index],
            scoring="neg_mean_absolute_error",
            n_repeats=10,
            random_state=42,
            n_jobs=-1,
        )
        fold_importances.append(permutation.importances_mean)
    result = pd.DataFrame(
        {
            "feature": features.columns,
            "mean_importance": np.mean(fold_importances, axis=0),
            "std_importance": np.std(fold_importances, axis=0),
        }
    ).sort_values("mean_importance", ascending=False)
    result.to_csv(OUTPUT_DIR / "source_grouped_permutation_importance.csv", index=False)
    print("\nSource-grouped permutation importance:")
    print(result.head(15).to_string(index=False))


def analyze_source_errors(data: pd.DataFrame) -> None:
    """Relate source-grouped errors to source coverage and target distribution."""
    diagnostics = pd.read_csv(OUTPUT_DIR / "source_grouped_diagnostics.csv")
    source_summary = (
        data.groupby("source")
        .agg(
            source_rows=("source", "size"),
            unique_alloys=("Alloy_ID", "nunique"),
            temperature_min=("temperature", "min"),
            temperature_max=("temperature", "max"),
            time_min=("time", "min"),
            time_max=("time", "max"),
            target_median=("specific_mass_change", "median"),
            target_mean=("specific_mass_change", "mean"),
        )
        .join(
            diagnostics.groupby("source").agg(
                source_grouped_mae_log10=(
                    "absolute_residual_log10",
                    "mean",
                ),
                source_grouped_median_error_log10=(
                    "absolute_residual_log10",
                    "median",
                ),
            )
        )
        .sort_values("source_grouped_mae_log10", ascending=False)
    )
    source_summary.to_csv(OUTPUT_DIR / "source_coverage_and_errors.csv")

    correlations = source_summary[
        [
            "source_rows",
            "unique_alloys",
            "temperature_min",
            "temperature_max",
            "time_min",
            "time_max",
            "target_median",
            "target_mean",
            "source_grouped_mae_log10",
        ]
    ].corr(method="spearman")["source_grouped_mae_log10"].drop(
        "source_grouped_mae_log10"
    )
    correlations.to_csv(OUTPUT_DIR / "source_error_correlations.csv")

    print("\nHighest-error sources:")
    print(source_summary.head(10).to_string())
    print("\nSpearman correlations with source-grouped error:")
    print(correlations.to_string())

    plt.figure(figsize=(8, 5))
    plt.scatter(
        source_summary["source_rows"],
        source_summary["source_grouped_mae_log10"],
        s=45,
        alpha=0.8,
    )
    plt.xlabel("Records per source")
    plt.ylabel("Source-grouped MAE (log10)")
    plt.title("Source-level error versus source sample size")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "source_error_vs_sample_size.png", dpi=300)
    plt.close()


def source_effect_baseline(data: pd.DataFrame, y_log: pd.Series) -> None:
    """Quantify the benefit of memorizing source-specific offsets."""
    features = build_features(data)
    numeric_columns = list(features.columns)
    combined = features.copy()
    combined["source"] = data["source"]
    preprocessor = ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric_columns),
            ("source", OneHotEncoder(handle_unknown="ignore"), ["source"]),
        ]
    )
    model = make_pipeline(preprocessor, Ridge(alpha=10.0))
    rows = []
    validation_specs = [
        ("random_record", KFold(n_splits=5, shuffle=True, random_state=42), None),
        ("source_grouped", GroupKFold(n_splits=5), data["source"]),
    ]
    for validation_name, splitter, groups in validation_specs:
        prediction = cross_val_predict(
            model,
            combined,
            y_log,
            groups=groups,
            cv=splitter,
            n_jobs=1,
        )
        rows.append(
            {
                "validation": validation_name,
                "model": "ridge_with_source_fixed_effect",
                "mae_log10": mean_absolute_error(y_log, prediction),
                "rmse_log10": np.sqrt(mean_squared_error(y_log, prediction)),
                "r2_log10": r2_score(y_log, prediction),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_DIR / "source_effect_baseline.csv", index=False)
    print("\nSource fixed-effect baseline:")
    print(result.to_string(index=False))


def source_density_sensitivity(data: pd.DataFrame) -> None:
    """Check source-grouped performance after excluding very sparse sources."""
    source_counts = data["source"].value_counts()
    rows = []
    for minimum_rows in [1, 3, 5, 10]:
        selected_sources = source_counts[source_counts >= minimum_rows].index
        subset = data[data["source"].isin(selected_sources)].copy()
        features = build_features(subset)
        target = np.log10(subset["specific_mass_change"])
        model = ExtraTreesRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        prediction = cross_val_predict(
            model,
            features,
            target,
            groups=subset["source"],
            cv=GroupKFold(n_splits=5),
            n_jobs=1,
        )
        rows.append(
            {
                "minimum_source_rows": minimum_rows,
                "sources_retained": int(subset["source"].nunique()),
                "records_retained": int(len(subset)),
                "mae_log10": mean_absolute_error(target, prediction),
                "rmse_log10": np.sqrt(mean_squared_error(target, prediction)),
                "r2_log10": r2_score(target, prediction),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_DIR / "source_density_sensitivity.csv", index=False)
    print("\nSource density sensitivity:")
    print(result.to_string(index=False))


def save_publication_figure(fig: plt.Figure, stem: str) -> None:
    """Save a high-resolution preview and a vector copy of a figure."""
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{stem}.png", dpi=400, bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def create_candidate_figures() -> None:
    """Create consistently styled figures from the saved analysis results."""
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    validation_labels = {
        "random_record": "Record-wise",
        "alloy_grouped": "Alloy-grouped",
        "source_grouped": "Source-grouped",
    }
    model_labels = {
        "extra_trees": "Extra Trees",
        "random_forest": "Random forest",
        "ridge": "Ridge",
    }
    model_colors = {
        "extra_trees": "#4C78A8",
        "random_forest": "#F58518",
        "ridge": "#54A24A",
    }
    metrics = pd.read_csv(OUTPUT_DIR / "baseline_validation_metrics.csv")

    # Pair MAE and RMSE so both error measures remain visible at a shared scale.
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True)
    for ax, metric, title in zip(
        axes,
        ["mae_log10", "rmse_log10"],
        ["Mean absolute error", "Root mean squared error"],
    ):
        table = metrics.pivot(index="validation", columns="model", values=metric)
        table = table.reindex(list(validation_labels)).rename(
            index=validation_labels, columns=model_labels
        )
        table.plot(
            kind="bar",
            ax=ax,
            color=[model_colors[key] for key in model_labels],
            rot=0,
            width=0.76,
            legend=False,
        )
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", padding=2, fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("")
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Error on log$_{10}$ net mass change")
    axes[1].legend(
        [plt.Rectangle((0, 0), 1, 1, color=model_colors[key]) for key in model_labels],
        list(model_labels.values()),
        frameon=False,
        loc="upper left",
    )
    save_publication_figure(fig, "validation_error_by_group")

    kinetics = pd.read_csv(OUTPUT_DIR / "kinetic_exponents.csv")
    exponent = kinetics["kinetic_exponent_n"]
    q25, median, q75 = exponent.quantile([0.25, 0.5, 0.75])
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.hist(exponent, bins="fd", color="#4C78A8", edgecolor="white", linewidth=0.8)
    ax.axvspan(q25, q75, color="#72B7B2", alpha=0.18, label="Interquartile range")
    ax.axvline(median, color="#1F4E79", linewidth=2, label=f"Median = {median:.2f}")
    ax.axvline(0.5, color="#E45756", linestyle="--", linewidth=1.4, label="n = 0.5")
    ax.axvline(1.0, color="#54A24A", linestyle=":", linewidth=1.6, label="n = 1.0")
    ax.set_xlabel("Empirical exponent, n, from net mass change")
    ax.set_ylabel("Number of source–alloy–temperature series")
    ax.set_title(f"Power-law exponent distribution (n = {len(exponent)} series)")
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    save_publication_figure(fig, "kinetic_exponent_distribution")

    holdout = pd.read_csv(OUTPUT_DIR / "source_grouped_bootstrap_scores.csv")
    scores = holdout["r2_log10"]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.hist(scores, bins="sturges", color="#E45756", edgecolor="white", linewidth=0.8)
    ax.axvline(scores.mean(), color="#222222", linestyle="--", linewidth=1.5,
               label=f"Mean = {scores.mean():.2f}")
    ax.axvline(scores.median(), color="#4C78A8", linestyle="-.", linewidth=1.5,
               label=f"Median = {scores.median():.2f}")
    ax.axvline(0.0, color="#555555", linestyle=":", linewidth=1.4, label="$R^2$ = 0")
    ax.set_xlabel("$R^2$ on held-out sources")
    ax.set_ylabel("Number of repeated holdouts")
    ax.set_title(f"Variation across {len(scores)} source holdouts")
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    save_publication_figure(fig, "source_grouped_bootstrap_r2")

    source_effect = pd.read_csv(OUTPUT_DIR / "source_effect_baseline.csv")
    ridge_baseline = metrics.loc[
        metrics["model"].eq("ridge")
        & metrics["validation"].isin(["random_record", "source_grouped"])
    ].copy()
    ridge_baseline["model"] = "Without source indicators"
    source_effect["model"] = "With source indicators"
    source_effect_plot = pd.concat(
        [ridge_baseline[["validation", "model", "r2_log10"]],
         source_effect[["validation", "model", "r2_log10"]]],
        ignore_index=True,
    )
    source_effect_plot["validation"] = source_effect_plot["validation"].map(
        {"random_record": "Record-wise", "source_grouped": "Source-grouped"}
    )
    source_effect_plot = source_effect_plot.pivot(
        index="validation", columns="model", values="r2_log10"
    ).reindex(index=["Record-wise", "Source-grouped"])
    ax = source_effect_plot.plot(
        kind="bar",
        figsize=(7.6, 4.6),
        ylim=(0, 0.9),
        color=["#F58518", "#4C78A8"],
        rot=0,
        width=0.72,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=2, fontsize=9)
    ax.set_ylabel("$R^2$ on log$_{10}$ target")
    ax.set_xlabel("")
    ax.set_title("Ridge model: contribution of source indicators")
    ax.legend(title="Model features", frameon=False)
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    save_publication_figure(ax.figure, "source_effect_baseline_r2")

def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = pd.read_csv(DATA_PATH)
    audit = validate_dataset(data)
    features = build_features(data)
    y_log = np.log10(data["specific_mass_change"])

    results: list[dict[str, object]] = []
    prediction_tables: dict[str, pd.DataFrame] = {}
    validation_specs = [
        ("random_record", None),
        ("alloy_grouped", data["Alloy_ID"]),
        ("source_grouped", data["source"]),
    ]
    for split_name, groups in validation_specs:
        split_results, predictions = run_validation(features, y_log, groups, split_name)
        results.extend(split_results)
        prediction_tables[split_name] = predictions

    result_table = pd.DataFrame(results)
    result_table.to_csv(OUTPUT_DIR / "baseline_validation_metrics.csv", index=False)
    for split_name, predictions in prediction_tables.items():
        output = data[["Alloy_ID", "source", "temperature", "time", "specific_mass_change"]].copy()
        output["target_log10"] = y_log
        for model_name in predictions:
            output[f"prediction_{model_name}"] = predictions[model_name]
        output.to_csv(OUTPUT_DIR / f"predictions_{split_name}.csv", index=False)

    with (OUTPUT_DIR / "dataset_audit.json").open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2)

    print(result_table.sort_values(["validation", "mae_log10"]).to_string(index=False))
    print("\nDataset audit:")
    print(json.dumps(audit, indent=2))
    run_extra_trees_diagnostics(features, y_log, data)
    analyze_kinetics(data)
    model_kinetic_exponents(data)
    compare_feature_variants(data, y_log)
    compare_composition_transforms(data, y_log)
    repeated_source_grouped_holdout(features, y_log, data)
    source_grouped_permutation_importance(features, y_log, data)
    analyze_source_errors(data)
    source_effect_baseline(data, y_log)
    source_density_sensitivity(data)
    create_candidate_figures()


if __name__ == "__main__":
    main()
