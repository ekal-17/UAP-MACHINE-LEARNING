import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import tensorflow as tf
from tensorflow import keras
from xgboost import XGBRegressor

DATA_PATH = Path("data/cleaned_global_ecommerce_data.csv")
ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Customer_Rating"
NUM_COLS = [
    "Customer_Age",
    "Unit_Price",
    "Quantity",
    "Discount_Applied",
    "Total_Revenue",
    "Delivery_Time_Days",
    "Month",
    "DayOfWeek",
]
CAT_COLS = ["Gender", "Location", "Product_Category", "Payment_Method"]


def main() -> None:
    np.random.seed(42)
    tf.random.set_seed(42)

    df = pd.read_csv(DATA_PATH).dropna(subset=[TARGET]).copy()
    dt = pd.to_datetime(df["Date"], errors="coerce")
    df["Month"] = dt.dt.month.fillna(0).astype(int)
    df["DayOfWeek"] = dt.dt.day_of_week.fillna(0).astype(int)

    X = df[NUM_COLS + CAT_COLS]
    y = df[TARGET].to_numpy(dtype=np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CAT_COLS,
            ),
        ]
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    joblib.dump(preprocessor, ARTIFACT_DIR / "preprocessor.joblib")

    # 1. XGBoost Regressor
    xgb_model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(X_train_proc, y_train)
    xgb_pred_raw = xgb_model.predict(X_test_proc)
    xgb_pred = np.clip(xgb_pred_raw, 1.0, 5.0)
    joblib.dump(xgb_model, ARTIFACT_DIR / "xgboost_model.joblib")

    # 2. Feedforward Neural Network (output terikat [1.0, 5.0] tanpa custom layer)
    reg = keras.regularizers.l2(1e-4)
    inputs = keras.layers.Input(shape=(X_train_proc.shape[1],))
    x = keras.layers.Dense(128, activation="relu", kernel_regularizer=reg)(inputs)
    x = keras.layers.Dropout(0.25)(x)
    x = keras.layers.Dense(64, activation="relu", kernel_regularizer=reg)(x)
    x = keras.layers.Dropout(0.15)(x)
    sig = keras.layers.Dense(1, activation="sigmoid")(x)
    outputs = keras.layers.Rescaling(scale=4.0, offset=1.0, name="rating_scale")(sig)

    fnn_model = keras.Model(inputs=inputs, outputs=outputs)
    fnn_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=[keras.metrics.RootMeanSquaredError(name="rmse")],
    )
    fnn_model.fit(
        X_train_proc,
        y_train,
        validation_split=0.15,
        epochs=40,
        batch_size=256,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True
            )
        ],
        verbose=0,
    )
    fnn_pred_raw = fnn_model.predict(X_test_proc, verbose=0).reshape(-1)
    fnn_pred = np.clip(fnn_pred_raw, 1.0, 5.0)
    fnn_model.save(ARTIFACT_DIR / "fnn_model.keras")

    # Ringkasan perbandingan
    summary_df = pd.DataFrame(
        [
            {
                "model": "XGBoost",
                "mae": float(mean_absolute_error(y_test, xgb_pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, xgb_pred))),
                "r2": float(r2_score(y_test, xgb_pred)),
            },
            {
                "model": "Feedforward_NN",
                "mae": float(mean_absolute_error(y_test, fnn_pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, fnn_pred))),
                "r2": float(r2_score(y_test, fnn_pred)),
            },
        ]
    ).sort_values("rmse")
    summary_df.to_csv(ARTIFACT_DIR / "metrics_comparison.csv", index=False)

    # XAI: Permutation Importance (XGBoost)
    sample_idx = np.random.choice(
        len(X_test_proc), size=min(3000, len(X_test_proc)), replace=False
    )
    perm = permutation_importance(
        xgb_model,
        X_test_proc[sample_idx],
        y_test[sample_idx],
        scoring="neg_root_mean_squared_error",
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )
    fi_df = (
        pd.DataFrame(
            {
                "feature": preprocessor.get_feature_names_out(),
                "importance_rmse": perm.importances_mean,
            }
        )
        .sort_values("importance_rmse", ascending=False)
        .head(12)
    )
    fi_df.to_csv(ARTIFACT_DIR / "xai_permutation_xgb.csv", index=False)

    # Grafik Actual vs Predicted (model terbaik)
    best_model_name = summary_df.iloc[0]["model"]
    best_pred = xgb_pred if best_model_name == "XGBoost" else fnn_pred
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(y_test[:2000], best_pred[:2000], alpha=0.35, s=14)
    ax.plot([1, 5], [1, 5], "--", color="red", linewidth=1.5)
    ax.set_xlabel("Actual Customer_Rating")
    ax.set_ylabel("Predicted Customer_Rating")
    ax.set_title(f"Actual vs Predicted ({best_model_name})")
    plt.tight_layout()
    plt.savefig(ARTIFACT_DIR / "actual_vs_pred.png", dpi=150)
    plt.close(fig)

    (ARTIFACT_DIR / "metadata.json").write_text(
        json.dumps(
            {
                "best_model": best_model_name,
                "num_cols": NUM_COLS,
                "cat_cols": CAT_COLS,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(summary_df.to_string(index=False))
    print(f"Best model: {best_model_name}")
    print(
        f"FNN pred -> min: {fnn_pred.min():.3f}, "
        f"mean: {fnn_pred.mean():.3f}, max: {fnn_pred.max():.3f}"
    )


if __name__ == "__main__":
    main()