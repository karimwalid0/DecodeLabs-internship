from pathlib import Path
import json
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "outputs"
INPUT_PATH = OUTPUT_DIR / "phase1_clean_data.csv"
TARGET_COL = "TotalPrice"
CORRELATION_THRESHOLD = 0.88

OUTPUT_DIR.mkdir(exist_ok=True)


def read_phase1_data(path: Path = INPUT_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    feature_df = df.copy()

    if "Date" in feature_df.columns:
        feature_df["OrderYear"] = feature_df["Date"].dt.year
        feature_df["OrderMonth"] = feature_df["Date"].dt.month
        feature_df["OrderQuarter"] = feature_df["Date"].dt.quarter
        feature_df["OrderDayOfWeek"] = feature_df["Date"].dt.dayofweek
        feature_df["IsWeekend"] = feature_df["OrderDayOfWeek"].isin([5, 6]).astype(int)
        feature_df["DaysFromFirstOrder"] = (feature_df["Date"] - feature_df["Date"].min()).dt.days

    if {"Quantity", "UnitPrice"}.issubset(feature_df.columns):
        feature_df["GrossAmount"] = feature_df["Quantity"] * feature_df["UnitPrice"]

    if {"TotalPrice", "Quantity"}.issubset(feature_df.columns):
        feature_df["AverageItemValue"] = feature_df["TotalPrice"] / feature_df["Quantity"].replace(0, np.nan)

    if {"TotalPrice", "ItemsInCart"}.issubset(feature_df.columns):
        feature_df["PricePerCartItem"] = feature_df["TotalPrice"] / feature_df["ItemsInCart"].replace(0, np.nan)

    if {"Quantity", "ItemsInCart"}.issubset(feature_df.columns):
        feature_df["CartConversionRate"] = feature_df["Quantity"] / feature_df["ItemsInCart"].replace(0, np.nan)

    if "CouponCode" in feature_df.columns:
        feature_df["HasCoupon"] = feature_df["CouponCode"].ne("NO_COUPON").astype(int)

        coupon_discount_map = {
            "NO_COUPON": 0,
            "SAVE10": 10,
            "FREESHIP": 0,
            "WINTER15": 15,
        }

        feature_df["CouponDiscountPct"] = feature_df["CouponCode"].map(coupon_discount_map).fillna(0)

    if "OrderStatus" in feature_df.columns:
        feature_df["IsDelivered"] = feature_df["OrderStatus"].eq("Delivered").astype(int)
        feature_df["IsCancelledOrReturned"] = feature_df["OrderStatus"].isin(["Cancelled", "Returned"]).astype(int)

    feature_df.replace([np.inf, -np.inf], np.nan, inplace=True)

    numeric_cols = feature_df.select_dtypes(include=[np.number]).columns
    feature_df[numeric_cols] = feature_df[numeric_cols].fillna(feature_df[numeric_cols].median(numeric_only=True))

    return feature_df


def encode_and_drop_unusable_columns(df: pd.DataFrame) -> pd.DataFrame:
    model_df = df.copy()

    high_cardinality_or_id_cols = [
        "OrderID",
        "CustomerID",
        "TrackingNumber",
        "ShippingAddress",
        "Date",
    ]

    cols_to_drop = [col for col in high_cardinality_or_id_cols if col in model_df.columns]
    model_df = model_df.drop(columns=cols_to_drop)

    categorical_cols = model_df.select_dtypes(include=["object", "category"]).columns.tolist()
    model_df = pd.get_dummies(model_df, columns=categorical_cols, drop_first=False, dtype=int)

    return model_df


def remove_multicollinearity(df: pd.DataFrame, target_col: str = TARGET_COL, threshold: float = CORRELATION_THRESHOLD) -> tuple[pd.DataFrame, pd.DataFrame]:
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' does not exist.")

    numeric_df = df.select_dtypes(include=[np.number]).copy()
    feature_cols = [col for col in numeric_df.columns if col != target_col]

    corr_matrix = numeric_df[feature_cols].corr().abs()
    target_corr = numeric_df[feature_cols + [target_col]].corr()[target_col].abs().drop(target_col)

    upper_triangle = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    dropped = set()
    decisions = []

    for feature_b in upper_triangle.columns:
        high_corr_partners = upper_triangle.index[upper_triangle[feature_b] > threshold].tolist()

        for feature_a in high_corr_partners:
            if feature_a in dropped or feature_b in dropped:
                continue

            corr_to_target_a = target_corr.get(feature_a, 0)
            corr_to_target_b = target_corr.get(feature_b, 0)

            if corr_to_target_a >= corr_to_target_b:
                drop_feature = feature_b
                keep_feature = feature_a
            else:
                drop_feature = feature_a
                keep_feature = feature_b

            dropped.add(drop_feature)

            decisions.append({
                "feature_a": feature_a,
                "feature_b": feature_b,
                "pair_abs_corr": round(float(upper_triangle.loc[feature_a, feature_b]), 4),
                "corr_feature_a_to_target": round(float(corr_to_target_a), 4),
                "corr_feature_b_to_target": round(float(corr_to_target_b), 4),
                "kept_feature": keep_feature,
                "dropped_feature": drop_feature,
                "reason": "Dropped weaker target-correlated feature from a highly collinear pair",
            })

    reduced_df = df.drop(columns=sorted(dropped), errors="ignore")
    decisions_df = pd.DataFrame(decisions)

    corr_matrix.to_csv(OUTPUT_DIR / "phase2_feature_correlation_matrix.csv")
    decisions_df.to_csv(OUTPUT_DIR / "phase2_multicollinearity_decisions.csv", index=False)

    return reduced_df, decisions_df


def save_feature_catalog(raw_features: pd.DataFrame, encoded_features: pd.DataFrame, final_features: pd.DataFrame) -> None:
    catalog = {
        "raw_feature_engineered_shape": list(raw_features.shape),
        "encoded_shape_before_collinearity": list(encoded_features.shape),
        "final_shape_after_collinearity": list(final_features.shape),
        "engineered_features": [
            "OrderYear",
            "OrderMonth",
            "OrderQuarter",
            "OrderDayOfWeek",
            "IsWeekend",
            "DaysFromFirstOrder",
            "GrossAmount",
            "AverageItemValue",
            "PricePerCartItem",
            "CartConversionRate",
            "HasCoupon",
            "CouponDiscountPct",
            "IsDelivered",
            "IsCancelledOrReturned",
        ],
        "target_column": TARGET_COL,
        "correlation_threshold": CORRELATION_THRESHOLD,
    }

    with open(OUTPUT_DIR / "phase2_feature_catalog.json", "w", encoding="utf-8") as file:
        json.dump(catalog, file, indent=4)


def main() -> None:
    phase1_df = read_phase1_data()

    engineered_df = engineer_features(phase1_df)
    encoded_df = encode_and_drop_unusable_columns(engineered_df)
    final_df, _ = remove_multicollinearity(encoded_df)

    engineered_df.to_csv(OUTPUT_DIR / "phase2_feature_engineered_readable.csv", index=False)
    encoded_df.to_csv(OUTPUT_DIR / "phase2_encoded_before_collinearity.csv", index=False)
    final_df.to_csv(OUTPUT_DIR / "phase2_features_after_collinearity.csv", index=False)

    save_feature_catalog(engineered_df, encoded_df, final_df)

    print("Phase 2 completed.")
    print(f"Saved final Phase 2 features to: {OUTPUT_DIR / 'phase2_features_after_collinearity.csv'}")


if __name__ == "__main__":
    main()
