from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"


def ensure_dirs() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)


def create_sales_data(rows: int = 2200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    regions = ["North", "South", "East", "West", "Central"]
    categories = {
        "Technology": ["Laptop", "Monitor", "Keyboard", "Router", "Printer"],
        "Furniture": ["Office Chair", "Desk", "Bookshelf", "Cabinet", "Table"],
        "Office Supplies": ["Notebook", "Pen Set", "Paper Ream", "Stapler", "Folders"],
    }

    records = []
    for order_id in range(1, rows + 1):
        category = rng.choice(list(categories), p=[0.38, 0.27, 0.35])
        product = rng.choice(categories[category])
        region = rng.choice(regions, p=[0.22, 0.20, 0.18, 0.25, 0.15])
        date = pd.Timestamp(rng.choice(dates))
        quantity = int(rng.integers(1, 9))

        base_price = {
            "Laptop": 850,
            "Monitor": 260,
            "Keyboard": 55,
            "Router": 120,
            "Printer": 190,
            "Office Chair": 180,
            "Desk": 320,
            "Bookshelf": 210,
            "Cabinet": 260,
            "Table": 240,
            "Notebook": 8,
            "Pen Set": 12,
            "Paper Ream": 6,
            "Stapler": 14,
            "Folders": 5,
        }[product]
        seasonal_boost = 1.18 if date.month in [10, 11, 12] else 1.0
        discount = rng.choice([0, 0.05, 0.1, 0.15], p=[0.55, 0.25, 0.15, 0.05])
        unit_price = round(base_price * seasonal_boost * rng.normal(1.0, 0.08), 2)
        sales = round(quantity * unit_price * (1 - discount), 2)
        profit_margin = {"Technology": 0.22, "Furniture": 0.18, "Office Supplies": 0.31}[category]
        profit = round(sales * rng.normal(profit_margin, 0.04), 2)

        records.append(
            {
                "order_id": f"SO-{order_id:05d}",
                "order_date": date,
                "region": region,
                "category": category,
                "product": product,
                "quantity": quantity,
                "unit_price": unit_price,
                "discount": discount,
                "sales": sales,
                "profit": profit,
            }
        )

    return pd.DataFrame(records).sort_values("order_date")


def plot_bar(series: pd.Series, title: str, ylabel: str, filename: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    series.plot(kind="bar", ax=ax, color="#2f7d80")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=160)
    plt.close(fig)


def analyze_sales(df: pd.DataFrame) -> dict[str, pd.DataFrame | pd.Series | float]:
    df = df.copy()
    df["order_month"] = df["order_date"].dt.to_period("M").dt.to_timestamp()

    monthly = df.groupby("order_month", as_index=True).agg(
        sales=("sales", "sum"),
        profit=("profit", "sum"),
        orders=("order_id", "nunique"),
    )
    top_products = df.groupby("product")["sales"].sum().sort_values(ascending=False).head(10)
    category = df.groupby("category").agg(
        sales=("sales", "sum"),
        profit=("profit", "sum"),
        quantity=("quantity", "sum"),
    ).sort_values("sales", ascending=False)
    region = df.groupby("region").agg(
        sales=("sales", "sum"),
        profit=("profit", "sum"),
        orders=("order_id", "nunique"),
    ).sort_values("sales", ascending=False)

    return {
        "monthly": monthly,
        "top_products": top_products,
        "category": category,
        "region": region,
        "total_sales": float(df["sales"].sum()),
        "total_profit": float(df["profit"].sum()),
        "total_orders": float(df["order_id"].nunique()),
    }


def create_charts(results: dict[str, pd.DataFrame | pd.Series | float]) -> None:
    monthly = results["monthly"]
    fig, ax = plt.subplots(figsize=(11, 5))
    monthly["sales"].plot(ax=ax, marker="o", color="#2458a6")
    ax.set_title("Monthly Revenue Trend")
    ax.set_ylabel("Revenue")
    ax.set_xlabel("")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "monthly_revenue_trend.png", dpi=160)
    plt.close(fig)

    plot_bar(results["top_products"], "Top 10 Products by Revenue", "Revenue", "top_products.png")
    plot_bar(results["category"]["sales"], "Category Revenue", "Revenue", "category_revenue.png")
    plot_bar(results["region"]["sales"], "Regional Revenue Performance", "Revenue", "regional_revenue.png")


def money(value: float) -> str:
    return f"${value:,.0f}"


def write_report(results: dict[str, pd.DataFrame | pd.Series | float]) -> None:
    monthly = results["monthly"]
    category = results["category"]
    region = results["region"]
    top_products = results["top_products"]

    best_month = monthly["sales"].idxmax().strftime("%B %Y")
    best_region = region.index[0]
    best_category = category.index[0]
    best_product = top_products.index[0]
    profit_margin = results["total_profit"] / results["total_sales"]

    report = f"""# Business Sales Performance Analytics

## Executive Summary

This report analyzes a simulated retail sales dataset for 2025 to identify revenue trends, top-selling products, category performance, and regional opportunities.

## Key KPIs

- Total revenue: {money(results["total_sales"])}
- Total profit: {money(results["total_profit"])}
- Profit margin: {profit_margin:.1%}
- Orders analyzed: {int(results["total_orders"]):,}
- Highest revenue month: {best_month}

## Main Insights

- {best_category} is the highest-value category, contributing {money(category.loc[best_category, "sales"])} in revenue.
- {best_product} is the top product by revenue and should remain a priority for inventory and promotion planning.
- {best_region} is the strongest region, generating {money(region.loc[best_region, "sales"])} in revenue.
- Q4 shows the strongest sales momentum, which suggests seasonal demand and a good window for bundled offers.

## Recommendations

- Increase stock and marketing support for high-revenue products before Q4.
- Use regional best practices from {best_region} to improve performance in lower-performing regions.
- Track discount levels closely so revenue growth does not reduce profit quality.
- Build monthly KPI reviews around revenue, profit margin, category mix, and regional performance.

## Output Files

- `data/sales_data.csv`
- `outputs/monthly_revenue_trend.png`
- `outputs/top_products.png`
- `outputs/category_revenue.png`
- `outputs/regional_revenue.png`
"""
    (OUTPUT_DIR / "sales_analysis_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    df = create_sales_data()
    df.to_csv(DATA_DIR / "sales_data.csv", index=False)
    results = analyze_sales(df)
    create_charts(results)
    write_report(results)
    print("Task 1 complete: sales dataset, charts, and report created.")


if __name__ == "__main__":
    main()
