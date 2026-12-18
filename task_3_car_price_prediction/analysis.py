"""Task 3: Car price prediction with feature engineering and random forest regression."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw" / "car_prices.csv"
OUTPUT = ROOT / "outputs"
TARGET = "price"


def load_data() -> pd.DataFrame:
    if not DATA.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA}. Run download_data.ps1 first.")
    df = pd.read_csv(DATA)
    df.columns = df.columns.str.strip()
    if TARGET not in df:
        raise ValueError(f"Expected a '{TARGET}' column, found: {list(df.columns)}")
    # Extract the manufacturer so a model can learn brand-level price patterns.
    if "CarName" in df:
        df["brand"] = df["CarName"].str.lower().str.split().str[0]
        df = df.drop(columns="CarName")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    return df.dropna(subset=[TARGET]).drop_duplicates().copy()


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    df = load_data()
    X = df.drop(columns=[TARGET, "car_ID"], errors="ignore")
    y = df[TARGET]
    numerical = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numerical),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    model = RandomForestRegressor(n_estimators=500, min_samples_leaf=1, random_state=42)
    pipeline = Pipeline([("preprocess", preprocessor), ("model", model)])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42)
    pipeline.fit(X_train, y_train)
    predicted = pipeline.predict(X_test)
    metrics = {
        "rows_analysed": int(len(df)),
        "mae": round(float(mean_absolute_error(y_test, predicted)), 2),
        "rmse": round(float(mean_squared_error(y_test, predicted) ** .5), 2),
        "r2": round(float(r2_score(y_test, predicted)), 3),
        "features_before_encoding": int(X.shape[1]),
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({"actual_price": y_test, "predicted_price": predicted, "absolute_error": abs(y_test - predicted)}).to_csv(OUTPUT / "test_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, predicted, alpha=.8, color="#2563eb")
    bounds = [min(y_test.min(), predicted.min()), max(y_test.max(), predicted.max())]
    ax.plot(bounds, bounds, "--", color="crimson", label="Perfect prediction")
    ax.set(title="Actual vs predicted car price", xlabel="Actual price", ylabel="Predicted price")
    ax.legend()
    fig.tight_layout(); fig.savefig(OUTPUT / "actual_vs_predicted.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.regplot(data=df, x="horsepower", y=TARGET, scatter_kws={"alpha": .6}, line_kws={"color": "crimson"}, ax=ax)
    ax.set(title="Horsepower and car price")
    fig.tight_layout(); fig.savefig(OUTPUT / "price_vs_horsepower.png", dpi=180); plt.close(fig)

    feature_names = pipeline.named_steps["preprocess"].get_feature_names_out()
    importance = pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
    importance["feature"] = importance["feature"].str.replace("numeric__", "", regex=False).str.replace("categorical__", "", regex=False)
    importance = importance.nlargest(15, "importance").sort_values("importance")
    importance.to_csv(OUTPUT / "feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(importance["feature"], importance["importance"], color="#10b981")
    ax.set(title="Top model features", xlabel="Random-forest importance", ylabel="Feature")
    fig.tight_layout(); fig.savefig(OUTPUT / "feature_importance.png", dpi=180); plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

