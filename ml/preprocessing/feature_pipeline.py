"""Reusable Scikit-learn feature preprocessing pipeline for solar telemetry."""

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NUMERIC_FEATURE_COLUMNS: tuple[str, ...] = (
    "dc_power",
    "ac_power",
    "daily_yield",
    "total_yield",
    "ambient_temperature",
    "module_temperature",
    "irradiation",
)


def build_feature_pipeline() -> Pipeline:
    """Return an unfitted median-imputer + standard-scaler Scikit-learn pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
