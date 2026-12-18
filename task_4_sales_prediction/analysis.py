"""Task 4: Predict sales from TV, radio, and newspaper advertising spend."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw" / "advertising.csv"
OUTPUT = ROOT / "outputs"
FEATURES = ["TV", "Radio", "Newspaper"]
TARGET = "Sales"


def load_data() -> pd.DataFrame:
    if not DATA.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA}. Run download_data.ps1 first.")
    df = pd.read_csv(DATA)
    df.columns = df.columns.str.strip().str.replace(" ", "", regex=False)
    unnamed = [c for c in df.columns if c.lower().startswith("unnamed")]
    df = df.drop(columns=unnamed, errors="ignore")
    rename_map = {
        "tv": "TV",
        "radio": "Radio",
        "newspaper": "Newspaper",
        "sales": "Sales",
    }
    rename_map = {column: rename_map.get(column.lower(), column) for column in df.columns}
    df = df.rename(columns=rename_map)
    required = set(FEATURES + [TARGET])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")
    for column in FEATURES + [TARGET]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df.dropna(subset=FEATURES + [TARGET]).drop_duplicates().copy()


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    predicted = model.predict(X_test)
    metrics = {
        "rows_analysed": int(len(df)),
        "mae": round(float(mean_absolute_error(y_test, predicted)), 3),
        "rmse": round(float(mean_squared_error(y_test, predicted) ** .5), 3),
        "r2": round(float(r2_score(y_test, predicted)), 3),
        "intercept": round(float(model.intercept_), 3),
        "coefficients": {feature: round(float(value), 3) for feature, value in zip(FEATURES, model.coef_)},
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({"actual_sales": y_test, "predicted_sales": predicted}).to_csv(OUTPUT / "test_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(df[FEATURES + [TARGET]].corr(), annot=True, cmap="Blues", vmin=-1, vmax=1, ax=ax)
    ax.set(title="Correlation between advertising channels and sales")
    fig.tight_layout(); fig.savefig(OUTPUT / "correlation_heatmap.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, predicted, alpha=.8, color="#2563eb")
    limits = [min(y_test.min(), predicted.min()), max(y_test.max(), predicted.max())]
    ax.plot(limits, limits, "--", color="crimson", label="Perfect prediction")
    ax.set(title="Actual vs predicted sales", xlabel="Actual sales", ylabel="Predicted sales")
    ax.legend()
    fig.tight_layout(); fig.savefig(OUTPUT / "actual_vs_predicted.png", dpi=180); plt.close(fig)

    importance = pd.DataFrame({"channel": FEATURES, "coefficient": model.coef_}).sort_values("coefficient", key=lambda s: s.abs(), ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=importance, x="coefficient", y="channel", ax=ax, color="#10b981")
    ax.set(title="Linear-model coefficients", xlabel="Estimated sales change per spend unit", ylabel="Channel")
    fig.tight_layout(); fig.savefig(OUTPUT / "channel_coefficients.png", dpi=180); plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

