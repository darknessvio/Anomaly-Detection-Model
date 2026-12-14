from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import BaseEstimator
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM


MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "unsw_nb15_model.joblib"
MAX_UPLOAD_ROWS = 2_000


class PCAReconstructionDetector(BaseEstimator):
    def __init__(self, n_components: int = 64, random_state: int = 42) -> None:
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> PCAReconstructionDetector:
        self.pca_ = PCA(
            n_components=self.n_components,
            svd_solver="randomized",
            random_state=self.random_state,
        )
        self.pca_.fit(X)
        self.n_features_in_ = self.pca_.n_features_in_
        return self

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        values = np.asarray(X, dtype=np.float32)
        reconstructed = self.pca_.inverse_transform(self.pca_.transform(values))
        return np.mean(np.square(values - reconstructed), axis=1)


@st.cache_resource
def load_model_bundle(path: str) -> dict[str, Any]:
    return joblib.load(path)


def validate_flows(
    uploaded: pd.DataFrame, bundle: dict[str, Any]
) -> tuple[pd.DataFrame, list[str], list[str]]:
    feature_columns: list[str] = bundle["feature_columns"]
    missing_columns = [column for column in feature_columns if column not in uploaded]
    if missing_columns:
        raise ValueError(f"Missing required feature columns: {', '.join(missing_columns)}")
    if len(uploaded) == 0:
        raise ValueError("The uploaded CSV has no flow rows.")
    if len(uploaded) > MAX_UPLOAD_ROWS:
        raise ValueError(
            f"The CSV contains {len(uploaded):,} rows; upload at most "
            f"{MAX_UPLOAD_ROWS:,} rows at a time."
        )

    flows = uploaded.loc[:, feature_columns].copy()
    warnings: list[str] = []
    errors: list[str] = []
    extra_columns = [column for column in uploaded if column not in feature_columns]
    if extra_columns:
        warnings.append(
            f"Ignored {len(extra_columns)} extra column(s), including any labels or IDs."
        )

    numeric_features: list[str] = bundle["numeric_features"]
    for column in numeric_features:
        raw = flows[column].replace(r"^\s*$", np.nan, regex=True)
        converted = pd.to_numeric(raw, errors="coerce")
        invalid = raw.notna() & converted.isna()
        if invalid.any():
            errors.append(
                f"{column}: {int(invalid.sum())} value(s) are not numeric."
            )
        non_finite = converted.notna() & ~np.isfinite(converted)
        if non_finite.any():
            errors.append(
                f"{column}: {int(non_finite.sum())} value(s) are not finite numbers."
            )
        negative = converted < 0
        if negative.any():
            errors.append(
                f"{column}: {int(negative.sum())} value(s) are below the valid minimum of 0."
            )
        bounds = bundle["observed_ranges"].get(column)
        if bounds is not None:
            outside = converted.notna() & (
                (converted < bounds[0]) | (converted > bounds[1])
            )
            if outside.any():
                warnings.append(
                    f"{column}: {int(outside.sum())} value(s) fall outside the "
                    "training range; they are retained for scoring."
                )
        flows[column] = converted

    category_levels: dict[str, list[str]] = bundle["category_levels"]
    for column in bundle["categorical_features"]:
        raw = flows[column].replace(r"^\s*$", np.nan, regex=True)
        normalized = raw.astype("object")
        missing_mask = pd.isna(normalized)
        known = set(category_levels[column])
        unknown = sorted(
            {
                str(value)
                for value in normalized[~missing_mask].unique()
                if str(value) not in known
            }
        )
        if unknown:
            preview = ", ".join(unknown[:5])
            suffix = " ..." if len(unknown) > 5 else ""
            warnings.append(
                f"{column}: unknown category value(s) {preview}{suffix}; "
                "the encoder will ignore them."
            )
        flows[column] = normalized

    missing_cells = int(flows.isna().sum().sum())
    if missing_cells:
        warnings.append(
            f"{missing_cells:,} missing feature value(s) will be imputed by the "
            "saved training-only preprocessing pipeline."
        )
    if errors:
        raise ValueError("\n".join(errors))
    return flows, warnings, extra_columns


def detector_anomaly_scores(detector: Any, transformed: np.ndarray) -> np.ndarray:
    if isinstance(detector, PCAReconstructionDetector):
        return detector.anomaly_score(transformed)
    if isinstance(detector, IsolationForest):
        return -detector.score_samples(transformed)
    if isinstance(detector, (LocalOutlierFactor, OneClassSVM)):
        return -detector.decision_function(transformed)
    raise TypeError(f"Unsupported anomaly detector: {type(detector).__name__}")


def anomaly_scores(pipeline: Any, flows: pd.DataFrame) -> np.ndarray:
    transformed = pipeline.named_steps["preprocess"].transform(flows)
    return detector_anomaly_scores(pipeline.named_steps["classifier"], transformed)


def local_ablation(
    pipeline: Any,
    flow: pd.DataFrame,
    prototype: dict[str, Any],
    feature_columns: list[str],
) -> pd.DataFrame:
    original_score = float(anomaly_scores(pipeline, flow)[0])
    explanations: list[dict[str, Any]] = []
    for column in feature_columns:
        altered = flow.copy()
        altered.loc[:, column] = prototype[column]
        replacement_score = float(anomaly_scores(pipeline, altered)[0])
        explanations.append(
            {
                "Feature": column,
                "Input value": flow.iloc[0][column],
                "Benign prototype": prototype[column],
                "Score decrease if replaced": original_score - replacement_score,
            }
        )
    result = pd.DataFrame(explanations)
    result["Absolute contribution"] = result["Score decrease if replaced"].abs()
    return result.sort_values("Absolute contribution", ascending=False)


if __name__ == "__main__":
    st.set_page_config(page_title="Unknown Network Anomaly Explorer", layout="wide")
    st.title("Unknown Network Anomaly Explorer")
    st.caption(
        "Learns typical benign UNSW-NB15 flow patterns and flags deviations for analyst "
        "review. An anomaly score is not proof of an attack."
    )

    if not MODEL_PATH.is_file():
        st.error(
            f"Model bundle not found at `{MODEL_PATH}`. Run every cell in "
            "`unknown_network_anomaly_explorer.ipynb` first."
        )
        st.stop()

    bundle = load_model_bundle(str(MODEL_PATH))
    detector = bundle["pipeline"].named_steps.get("classifier")
    if not isinstance(
        detector,
        (PCAReconstructionDetector, IsolationForest, LocalOutlierFactor, OneClassSVM),
    ):
        st.error(
            f"The saved model uses {type(detector).__name__}, from the earlier "
            "supervised workflow. This app requires a supported anomaly detector. "
            "Run `unknown_network_anomaly_explorer.ipynb` from the first cell "
            "through the final audit to create a compatible model bundle."
        )
        st.stop()
    feature_columns = bundle["feature_columns"]
    st.info(
        f"Model: {bundle['model_name']} | Anomaly review threshold selected on validation data: "
        f"{bundle['threshold']:.3f}. Anomaly scores are uncalibrated."
    )

    with st.expander("How to use this app", expanded=True):
        st.markdown(
            "Upload a CSV with one flow per row and every required feature column. "
            "Download the included benign-prototype row as a schema example. The app "
            "ignores extra fields, validates values, and uses the exact preprocessing "
            "pipeline saved by the notebook. Missing values are imputed with a warning; "
            "unknown categories are reported and handled by the trained encoder."
        )

    template = pd.DataFrame([bundle["normal_prototype"]], columns=feature_columns)
    st.download_button(
        "Download one-row CSV template",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="unsw_nb15_flow_template.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload network-flow CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            uploaded = pd.read_csv(uploaded_file)
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
            st.error(f"Could not read the CSV: {exc}")
            st.stop()

        try:
            flows, validation_warnings, _ = validate_flows(uploaded, bundle)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

        for warning in validation_warnings:
            st.warning(warning)

        scores = anomaly_scores(bundle["pipeline"], flows)
        predictions = scores >= bundle["threshold"]
        results = pd.DataFrame(
            {
                "Row": np.arange(1, len(flows) + 1),
                "Review result": np.where(predictions, "Anomalous - review", "Typical"),
                "Anomaly score": scores,
            }
        )

        flagged_count = int(predictions.sum())
        left, right = st.columns(2)
        left.metric("Flows to review", f"{flagged_count:,}")
        right.metric("Flows scored", f"{len(flows):,}")
        st.dataframe(results, use_container_width=True, hide_index=True)
        st.download_button(
            "Download predictions",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="unsw_nb15_predictions.csv",
            mime="text/csv",
        )

        st.subheader("Global behavior")
        st.caption(
            "Permutation importance measures how much validation average precision "
            "changed when one feature was shuffled. It describes this benchmark model, "
            "not a causal effect."
        )
        importance = pd.DataFrame(bundle["global_importance"])
        st.dataframe(importance.head(12), use_container_width=True, hide_index=True)

        st.subheader("Local review")
        selected_row = st.selectbox(
            "Choose a flow to explain",
            options=list(range(len(flows))),
            format_func=lambda index: f"CSV row {index + 1}",
        )
        explanation = local_ablation(
            bundle["pipeline"],
            flows.iloc[[selected_row]],
            bundle["normal_prototype"],
            feature_columns,
        )
        st.caption(
            "For each feature, this replaces only that value with the benign-training "
            "prototype value and records the score change. This simple ablation is "
            "approximate, ignores feature dependence, and is not causal."
        )
        top_explanation = explanation.head(10).sort_values(
            "Score decrease if replaced"
        )
        chart = top_explanation.set_index("Feature")[
            "Score decrease if replaced"
        ].plot.barh(figsize=(8, 5))
        chart.set_xlabel("Score decrease if replaced")
        chart.set_ylabel("")
        st.pyplot(chart.figure, clear_figure=True)

    st.divider()
    st.caption(
        "UNSW-NB15 is an academic research benchmark with synthetic attacks and "
        "collection-specific patterns. Verify alerts against independent evidence."
    )
