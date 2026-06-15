from pathlib import Path
import json
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "Dataset for Data Analytics.xlsx"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


def read_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_excel(path)
    df.columns = df.columns.str.strip()
    return df


def build_eda_reports(df: pd.DataFrame) -> None:
    missing_report = (
        pd.DataFrame({
            "column": df.columns,
            "dtype": df.dtypes.astype(str).values,
            "missing_count": df.isna().sum().values,
            "missing_pct": (df.isna().mean().values * 100).round(2),
            "unique_count": [df[col].nunique(dropna=True) for col in df.columns],
        })
        .sort_values(["missing_pct", "column"], ascending=[False, True])
    )

    numeric_profile = df.select_dtypes(include=[np.number]).describe().T
    if not numeric_profile.empty:
        numeric_profile["skewness"] = df.select_dtypes(include=[np.number]).skew()

    categorical_cols = df.select_dtypes(include=["object", "category"]).columns
    categorical_profile = pd.DataFrame({
        "column": categorical_cols,
        "unique_count": [df[col].nunique(dropna=True) for col in categorical_cols],
        "top_value": [df[col].mode(dropna=True).iloc[0] if not df[col].mode(dropna=True).empty else np.nan for col in categorical_cols],
        "top_value_frequency": [df[col].value_counts(dropna=True).iloc[0] if not df[col].value_counts(dropna=True).empty else 0 for col in categorical_cols],
    })

    missing_report.to_csv(OUTPUT_DIR / "phase1_missing_report.csv", index=False)
    numeric_profile.to_csv(OUTPUT_DIR / "phase1_numeric_profile.csv")
    categorical_profile.to_csv(OUTPUT_DIR / "phase1_categorical_profile.csv", index=False)


def global_mode(series: pd.Series):
    mode_values = series.mode(dropna=True)
    return mode_values.iloc[0] if not mode_values.empty else "UNKNOWN"


def groupwise_mode_impute(df: pd.DataFrame, target_col: str, group_cols: list[str]) -> pd.Series:
    clean_group_cols = [col for col in group_cols if col in df.columns and col != target_col]
    global_value = global_mode(df[target_col])

    if not clean_group_cols:
        return df[target_col].fillna(global_value)

    grouped_modes = (
        df.dropna(subset=[target_col])
        .groupby(clean_group_cols, dropna=False)[target_col]
        .agg(lambda x: x.mode(dropna=True).iloc[0] if not x.mode(dropna=True).empty else global_value)
    )

    def get_group_value(row: pd.Series):
        key = tuple(row.values) if len(clean_group_cols) > 1 else row.iloc[0]
        return grouped_modes.get(key, global_value)

    mapped = df[clean_group_cols].apply(get_group_value, axis=1)
    return df[target_col].fillna(mapped).fillna(global_value)


def impute_missing_values(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    clean_df = df.copy()
    decisions = []
    missing_pct = clean_df.isna().mean()

    low_missing_cols = missing_pct[(missing_pct > 0) & (missing_pct < 0.05)].index.tolist()
    if low_missing_cols:
        before_rows = len(clean_df)
        clean_df = clean_df.dropna(subset=low_missing_cols)
        decisions.append({
            "column": ", ".join(low_missing_cols),
            "missing_pct": "<5%",
            "method": "row_deletion",
            "reason": "Very low missingness",
            "rows_before": before_rows,
            "rows_after": len(clean_df),
        })

    numeric_cols = clean_df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = clean_df.select_dtypes(include=["object", "category"]).columns.tolist()

    medium_numeric = [col for col in numeric_cols if 0.05 <= missing_pct.get(col, 0) <= 0.20]

    for col in medium_numeric:
        skewness = clean_df[col].skew()
        if abs(skewness) > 1:
            fill_value = clean_df[col].median()
            method = "median"
        else:
            fill_value = clean_df[col].mean()
            method = "mean"

        clean_df[col] = clean_df[col].fillna(fill_value)
        decisions.append({
            "column": col,
            "missing_pct": round(float(missing_pct[col] * 100), 2),
            "method": method,
            "fill_value": float(fill_value),
        })

    high_numeric = [col for col in numeric_cols if missing_pct.get(col, 0) > 0.20]

    if high_numeric:
        try:
            from sklearn.impute import KNNImputer

            imputer = KNNImputer(n_neighbors=5)
            clean_df[numeric_cols] = imputer.fit_transform(clean_df[numeric_cols])
            decisions.append({
                "column": ", ".join(high_numeric),
                "missing_pct": ">20%",
                "method": "KNNImputer",
            })
        except Exception:
            for col in high_numeric:
                fill_value = clean_df[col].median()
                clean_df[col] = clean_df[col].fillna(fill_value)
                decisions.append({
                    "column": col,
                    "missing_pct": round(float(missing_pct[col] * 100), 2),
                    "method": "median_fallback",
                    "fill_value": float(fill_value),
                })

    business_group_cols = ["Product", "ReferralSource", "PaymentMethod", "OrderStatus"]

    for col in categorical_cols:
        pct = missing_pct.get(col, 0)

        if pct == 0:
            continue

        if col == "CouponCode":
            clean_df["CouponCode_WasMissing"] = clean_df[col].isna().astype(int)
            clean_df[col] = clean_df[col].fillna("NO_COUPON")
            decisions.append({
                "column": col,
                "missing_pct": round(float(pct * 100), 2),
                "method": "NO_COUPON",
                "fill_value": "NO_COUPON",
            })
        elif 0.05 <= pct <= 0.20:
            clean_df[col] = groupwise_mode_impute(clean_df, col, business_group_cols)
            decisions.append({
                "column": col,
                "missing_pct": round(float(pct * 100), 2),
                "method": "groupwise_mode",
            })
        elif pct > 0.20:
            clean_df[col] = clean_df[col].fillna("UNKNOWN")
            decisions.append({
                "column": col,
                "missing_pct": round(float(pct * 100), 2),
                "method": "UNKNOWN",
                "fill_value": "UNKNOWN",
            })

    decisions_df = pd.DataFrame(decisions)
    decisions_df.to_csv(OUTPUT_DIR / "phase1_imputation_decisions.csv", index=False)

    return clean_df, decisions_df


def winsorize_outliers_iqr(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    clean_df = df.copy()
    numeric_cols = clean_df.select_dtypes(include=[np.number]).columns.tolist()
    reports = []

    for col in numeric_cols:
        q1 = clean_df[col].quantile(0.25)
        q3 = clean_df[col].quantile(0.75)
        iqr = q3 - q1

        if pd.isna(iqr) or iqr == 0:
            reports.append({
                "column": col,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_bound": np.nan,
                "upper_bound": np.nan,
                "outliers_before": 0,
                "outliers_after": 0,
                "method": "skipped",
            })
            continue

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        mask_before = (clean_df[col] < lower_bound) | (clean_df[col] > upper_bound)

        clean_df[col] = clean_df[col].clip(lower=lower_bound, upper=upper_bound)

        mask_after = (clean_df[col] < lower_bound) | (clean_df[col] > upper_bound)

        reports.append({
            "column": col,
            "q1": round(float(q1), 4),
            "q3": round(float(q3), 4),
            "iqr": round(float(iqr), 4),
            "lower_bound": round(float(lower_bound), 4),
            "upper_bound": round(float(upper_bound), 4),
            "outliers_before": int(mask_before.sum()),
            "outliers_after": int(mask_after.sum()),
            "method": "IQR_winsorization",
        })

    outlier_report = pd.DataFrame(reports)
    outlier_report.to_csv(OUTPUT_DIR / "phase1_outlier_report.csv", index=False)

    return clean_df, outlier_report


def save_phase1_summary(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> None:
    summary = {
        "raw_shape": list(raw_df.shape),
        "clean_shape": list(clean_df.shape),
        "missing_before_total": int(raw_df.isna().sum().sum()),
        "missing_after_total": int(clean_df.isna().sum().sum()),
        "duplicate_order_ids_before": int(raw_df["OrderID"].duplicated().sum()) if "OrderID" in raw_df.columns else None,
        "duplicate_order_ids_after": int(clean_df["OrderID"].duplicated().sum()) if "OrderID" in clean_df.columns else None,
    }

    with open(OUTPUT_DIR / "phase1_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)


def main() -> None:
    raw_df = read_dataset()
    build_eda_reports(raw_df)

    imputed_df, _ = impute_missing_values(raw_df)
    clean_df, _ = winsorize_outliers_iqr(imputed_df)

    clean_df.to_csv(OUTPUT_DIR / "phase1_clean_data.csv", index=False)
    save_phase1_summary(raw_df, clean_df)

    print("Phase 1 completed.")
    print(f"Saved clean data to: {OUTPUT_DIR / 'phase1_clean_data.csv'}")


if __name__ == "__main__":
    main()
