from pathlib import Path
import json
import pickle
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "outputs"
INPUT_PATH = OUTPUT_DIR / "phase2_features_after_collinearity.csv"
TARGET_COL = "TotalPrice"

OUTPUT_DIR.mkdir(exist_ok=True)


def read_phase2_features(path: Path = INPUT_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def validate_contracts(df: pd.DataFrame, target_col: str = TARGET_COL) -> dict:
    report = {
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "checks": {},
        "failure_cases": [],
    }

    def add_check(name: str, passed: bool, details: str) -> None:
        report["checks"][name] = {
            "passed": bool(passed),
            "details": details,
        }

        if not passed:
            report["failure_cases"].append({
                "check": name,
                "details": details,
            })

    add_check(
        "target_exists",
        target_col in df.columns,
        f"Target column expected: {target_col}",
    )

    add_check(
        "no_missing_values",
        int(df.isna().sum().sum()) == 0,
        f"Total missing values: {int(df.isna().sum().sum())}",
    )

    numeric_df = df.select_dtypes(include=[np.number])

    add_check(
        "all_columns_are_numeric",
        numeric_df.shape[1] == df.shape[1],
        f"Numeric columns: {numeric_df.shape[1]} / {df.shape[1]}",
    )

    finite_ok = np.isfinite(numeric_df.to_numpy()).all()

    add_check(
        "finite_numeric_values",
        finite_ok,
        "All numeric values must be finite",
    )

    add_check(
        "unique_column_names",
        not df.columns.duplicated().any(),
        f"Duplicated columns: {df.columns[df.columns.duplicated()].tolist()}",
    )

    if target_col in df.columns:
        add_check(
            "non_negative_target",
            bool((df[target_col] >= 0).all()),
            f"Minimum target value: {float(df[target_col].min())}",
        )

    binary_like_columns = [
        col for col in df.columns
        if col != target_col and set(pd.Series(df[col].dropna().unique()).astype(float)).issubset({0.0, 1.0})
    ]

    report["binary_like_feature_count"] = len(binary_like_columns)
    report["continuous_feature_count"] = int(df.drop(columns=[target_col], errors="ignore").shape[1] - len(binary_like_columns))
    report["passed"] = all(item["passed"] for item in report["checks"].values())

    with open(OUTPUT_DIR / "phase3_validation_report.json", "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    if not report["passed"]:
        raise ValueError(f"Data contract validation failed. See: {OUTPUT_DIR / 'phase3_validation_report.json'}")

    return report


def split_binary_and_continuous_columns(df: pd.DataFrame, target_col: str = TARGET_COL) -> tuple[list[str], list[str]]:
    feature_cols = [col for col in df.columns if col != target_col]
    binary_cols = []
    continuous_cols = []

    for col in feature_cols:
        values = set(pd.Series(df[col].dropna().unique()).astype(float))

        if values.issubset({0.0, 1.0}):
            binary_cols.append(col)
        else:
            continuous_cols.append(col)

    return binary_cols, continuous_cols


def scale_continuous_features(df: pd.DataFrame, target_col: str = TARGET_COL) -> tuple[pd.DataFrame, dict]:
    try:
        from sklearn.preprocessing import StandardScaler
    except Exception as exc:
        raise ImportError("scikit-learn is required for StandardScaler. Run: pip install scikit-learn") from exc

    final_df = df.copy()

    binary_cols, continuous_cols = split_binary_and_continuous_columns(final_df, target_col=target_col)

    scaler = StandardScaler()

    if continuous_cols:
        final_df[continuous_cols] = scaler.fit_transform(final_df[continuous_cols])

    with open(OUTPUT_DIR / "phase3_standard_scaler.pkl", "wb") as file:
        pickle.dump(scaler, file)

    scaling_report = {
        "target_column_not_scaled": target_col,
        "binary_columns_not_scaled": binary_cols,
        "continuous_columns_scaled": continuous_cols,
        "scaler": "StandardScaler",
    }

    with open(OUTPUT_DIR / "phase3_scaling_report.json", "w", encoding="utf-8") as file:
        json.dump(scaling_report, file, indent=4)

    return final_df, scaling_report


def save_train_test_splits(final_df: pd.DataFrame, target_col: str = TARGET_COL) -> None:
    try:
        from sklearn.model_selection import train_test_split
    except Exception as exc:
        raise ImportError("scikit-learn is required for train_test_split. Run: pip install scikit-learn") from exc

    X = final_df.drop(columns=[target_col])
    y = final_df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    X_train.to_csv(OUTPUT_DIR / "X_train.csv", index=False)
    X_test.to_csv(OUTPUT_DIR / "X_test.csv", index=False)
    y_train.to_csv(OUTPUT_DIR / "y_train.csv", index=False)
    y_test.to_csv(OUTPUT_DIR / "y_test.csv", index=False)


def save_feature_store(final_df: pd.DataFrame) -> None:
    csv_path = OUTPUT_DIR / "phase3_model_ready_feature_store.csv"
    parquet_path = OUTPUT_DIR / "phase3_model_ready_feature_store.parquet"

    final_df.to_csv(csv_path, index=False)

    try:
        final_df.to_parquet(parquet_path, index=False)
    except Exception:
        pass


def main() -> None:
    phase2_df = read_phase2_features()

    validate_contracts(phase2_df)

    final_df, _ = scale_continuous_features(phase2_df)

    final_df.to_csv(OUTPUT_DIR / "phase3_model_ready_scaled.csv", index=False)

    save_train_test_splits(final_df)
    save_feature_store(final_df)

    print("Phase 3 completed.")
    print(f"Saved model-ready dataset to: {OUTPUT_DIR / 'phase3_model_ready_scaled.csv'}")


if __name__ == "__main__":
    main()
