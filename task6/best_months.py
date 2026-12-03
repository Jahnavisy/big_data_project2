from pathlib import Path
import pandas as pd

# Project paths
TEMP_PATH = Path("data/city_temperature.csv")
INCIDENT_PATH = Path("processed/neighbourhood_month.parquet")
OUTPUT_PATH = Path("results/t6_best_months.csv")

MONTH_NAMES = {
    1: "January", 2: "February", 3: "March",
    4: "April", 5: "May", 6: "June",
    7: "July", 8: "August", 9: "September",
    10: "October", 11: "November", 12: "December"
}


def main():
    # Load Seattle temperature data for 2020-2024
    temperatures = pd.read_csv(TEMP_PATH)

    temperatures = temperatures[
        (temperatures["City"].str.lower() == "seattle")
        & (temperatures["Country"] == "US")
        & (temperatures["Year"].between(2020, 2024))
    ]

    # Calculate average temperature for each calendar month
    monthly_temperature = (
        temperatures.groupby("Month")["AvgTemperature"]
        .mean()
        .rename("average_temperature_f")
        .rename_axis("month")
    )

    # Load Task 1 neighborhood-month summary for 2022-2024
    incidents = pd.read_parquet(INCIDENT_PATH)

    incidents = incidents[
        incidents["year"].between(2022, 2024)
    ]

    # Sum incidents across all neighborhoods for each year and month
    yearly_totals = (
        incidents.groupby(["year", "month"])["total_incidents"]
        .sum()
        .reset_index()
    )

    # Average the three yearly monthly totals
    monthly_incidents = (
        yearly_totals.groupby("month")["total_incidents"]
        .mean()
        .rename("average_monthly_incidents")
    )

    # Combine monthly results
    result = pd.concat(
        [monthly_temperature, monthly_incidents],
        axis=1
    ).reset_index()

    result["month_name"] = result["month"].map(MONTH_NAMES)
    result["distance_from_70_f"] = (
        result["average_temperature_f"] - 70
    ).abs()

    # Validate complete coverage
    if len(result) != 12 or result.isna().any().any():
        raise ValueError(
            "Expected complete temperature and incident data for all 12 months."
        )

    # Scoring rule:
    # Rank temperature by closeness to 70°F (lower is better).
    # Rank incidents by lower average monthly total (lower is better).
    # Add the two ranks. Lowest combined score is best.
    result["temperature_rank"] = result[
        "distance_from_70_f"
    ].rank(method="min", ascending=True)

    result["incident_rank"] = result[
        "average_monthly_incidents"
    ].rank(method="min", ascending=True)

    result["combined_rank_score"] = (
        result["temperature_rank"] + result["incident_rank"]
    )

    result = result.sort_values(
        ["combined_rank_score", "distance_from_70_f",
         "average_monthly_incidents"]
    ).reset_index(drop=True)

    result["recommendation_rank"] = range(1, 13)

    # Arrange columns
    result = result[
        [
            "recommendation_rank",
            "month",
            "month_name",
            "average_temperature_f",
            "distance_from_70_f",
            "average_monthly_incidents",
            "temperature_rank",
            "incident_rank",
            "combined_rank_score"
        ]
    ]

    # Round displayed numeric values
    numeric_columns = [
        "average_temperature_f",
        "distance_from_70_f",
        "average_monthly_incidents"
    ]
    result[numeric_columns] = result[numeric_columns].round(2)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False)

    print("Task 6 results saved:", OUTPUT_PATH)
    print("\nScoring rule:")
    print("1. Rank months by closeness to 70°F.")
    print("2. Rank months by lower average monthly reported incidents.")
    print("3. Add both ranks; the lowest combined score is best.")
    print("\nTop three recommended months:")
    print(result.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
