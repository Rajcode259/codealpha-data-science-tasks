"""Task 2: India unemployment analysis with a COVID-19 comparison."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw" / "unemployment_2020.csv"
OUTPUT = ROOT / "outputs"


def load_data() -> pd.DataFrame:
    if not DATA.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA}. Run download_data.ps1 first."
        )
    df = pd.read_csv(DATA)
    df.columns = df.columns.str.strip()
    required = {
        "Region", "Date", "Estimated Unemployment Rate (%)",
        "Estimated Employed", "Estimated Labour Participation Rate (%)",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")
    df["Date"] = pd.to_datetime(df["Date"].astype(str).str.strip(), dayfirst=True, errors="coerce")
    numeric = ["Estimated Unemployment Rate (%)", "Estimated Employed", "Estimated Labour Participation Rate (%)"]
    for column in numeric:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=["Date", "Region", *numeric]).copy()
    df["Month"] = df["Date"].dt.to_period("M").dt.to_timestamp()
    df["COVID period"] = df["Date"].ge(pd.Timestamp("2020-03-01"))
    return df


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    df = load_data()
    rate = "Estimated Unemployment Rate (%)"

    monthly = df.groupby("Month", as_index=False).agg(
        unemployment_rate=(rate, "mean"), employed=("Estimated Employed", "sum")
    )
    monthly.to_csv(OUTPUT / "monthly_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 5))
    sns.lineplot(data=monthly, x="Month", y="unemployment_rate", marker="o", ax=ax)
    ax.axvline(pd.Timestamp("2020-03-01"), color="crimson", linestyle="--", label="COVID period starts")
    ax.set(title="Average unemployment rate in India, 2020", ylabel="Unemployment rate (%)", xlabel="Month")
    ax.legend()
    fig.tight_layout(); fig.savefig(OUTPUT / "national_trend.png", dpi=180); plt.close(fig)

    regional = df.groupby("Region", as_index=False)[rate].mean().sort_values(rate, ascending=False)
    regional.to_csv(OUTPUT / "regional_average.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.barplot(data=regional.head(12), y="Region", x=rate, ax=ax, color="#3b82f6")
    ax.set(title="Regions with the highest average unemployment rate", xlabel="Average unemployment rate (%)", ylabel="Region")
    fig.tight_layout(); fig.savefig(OUTPUT / "highest_regions.png", dpi=180); plt.close(fig)

    heatmap = df.pivot_table(index="Region", columns=df["Month"].dt.strftime("%b"), values=rate, aggfunc="mean")
    month_order = [m for m in ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"] if m in heatmap]
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(heatmap[month_order], cmap="YlOrRd", linewidths=.3, ax=ax, cbar_kws={"label": "Unemployment rate (%)"})
    ax.set(title="Regional unemployment pattern by month")
    fig.tight_layout(); fig.savefig(OUTPUT / "regional_month_heatmap.png", dpi=180); plt.close(fig)

    comparison = df.groupby("COVID period")[rate].agg(["mean", "median", "count"]).round(2)
    before = comparison.loc[False, "mean"] if False in comparison.index else None
    after = comparison.loc[True, "mean"] if True in comparison.index else None
    insights = {
        "rows_analysed": int(len(df)),
        "period": f"{df['Date'].min():%Y-%m} to {df['Date'].max():%Y-%m}",
        "pre_covid_average_rate": before,
        "covid_period_average_rate": after,
        "change_percentage_points": round(after - before, 2) if before is not None and after is not None else None,
        "highest_average_region": regional.iloc[0]["Region"],
        "highest_average_region_rate": round(float(regional.iloc[0][rate]), 2),
    }
    (OUTPUT / "insights.json").write_text(json.dumps(insights, indent=2), encoding="utf-8")
    print(json.dumps(insights, indent=2))


if __name__ == "__main__":
    main()

