"""
# TASK 4: HOTEL PRICE AND NEARBY ANALYSIS
# CS4371 Group Project 2 - SafeStay
#
# This script:
# 1. Combines hotel listings, neighborhood assignments and hotel rates.
# 2. Calculates cheapest nightly rates and total stay prices.
# 3. Identifies budget hotels and hotels outside Task 2's top five.
# 4. Calculates nearby hotel distances using the Haversine formula.
# 5. Saves hotel comparisons and nearby alternatives to CSV files.
"""

import json
import math
import os
import pandas as pd
from datetime import datetime

HOTEL_FILE = "cache/task4/seattle_hotels.json"
NEIGHBORHOOD_FILE = "cache/task4/hotels_with_neighborhoods.json"
RATE_FILE = "cache/task4/seattle_rates.json"

JULY_FILE = "results/t2_outlook_july.csv"
DECEMBER_FILE = "results/t2_outlook_december.csv"

HOTEL_OUTPUT = "results/t4_hotels.csv"
NEARBY_OUTPUT = "results/t4_nearby.csv"

RADIUS_KM = 2.0


def haversine(lat1, lon1, lat2, lon2):
    radius = 6371

    lat1, lon1, lat2, lon2 = map(
        math.radians, [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    return radius * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def normalize_neighborhood(name):
    if not name:
        return ""

    name = name.upper().strip()

    mapping = {
        "DOWNTOWN": "DOWNTOWN COMMERCIAL",
        "CASCADE": "SLU/CASCADE",
        "SOUTH LAKE UNION": "SLU/CASCADE",
        "QUEEN ANNE": "QUEEN ANNE",
        "CAPITOL HILL": "CAPITOL HILL",
        "NORTHGATE": "NORTHGATE",
    }

    return mapping.get(name, name)


def load_data():
    with open(HOTEL_FILE, "r") as f:
        hotel_data = json.load(f)

    with open(NEIGHBORHOOD_FILE, "r") as f:
        neighborhood_data = json.load(f)

    with open(RATE_FILE, "r") as f:
        rate_data = json.load(f)

    return hotel_data, neighborhood_data, rate_data


def build_hotel_records(hotels, neighborhoods, rates, nights):
    neighborhood_lookup = {
        hotel["key"]: hotel.get("neighborhood", "Unknown")
        for hotel in neighborhoods
    }

    rate_lookup = {
        record["hotel_key"]: record
        for record in rates.get("rates", [])
    }

    records = []

    for hotel in hotels.get("hotels", []):
        key = hotel.get("key")
        geo = hotel.get("geo") or {}

        rate_record = rate_lookup.get(key)

        if not rate_record:
            continue

        response = rate_record.get("response") or {}
        result = response.get("result") or {}
        provider_rates = result.get("rates") or []

        usable_rates = [
            rate for rate in provider_rates
            if rate.get("rate") is not None
            and isinstance(rate.get("rate"), (int, float))
            and rate["rate"] > 0
        ]

        if not usable_rates:
            continue

        cheapest = min(usable_rates, key=lambda x: x["rate"])

        records.append({
            "hotel_name": hotel.get("name"),
            "hotel_key": key,
            "latitude": geo.get("latitude"),
            "longitude": geo.get("longitude"),
            "neighborhood": neighborhood_lookup.get(key, "Unknown"),
            "normalized_neighborhood": normalize_neighborhood(
                neighborhood_lookup.get(key, "Unknown")
            ),
            "cheapest_provider": cheapest.get("name"),
            "nightly_price": cheapest["rate"],
            "stay_total": cheapest["rate"] * nights,
            "currency": result.get("currency", "USD"),
            "providers_count": len(usable_rates),
            "providers": "; ".join(
                sorted(set(rate.get("name", "") for rate in usable_rates))
            ),
            "rate_retrieved_at": rate_record.get("retrieved_at"),
            "source": rate_record.get("source") or (
                "Xotelo" if not rate_record.get("fallback", False)
                else "Fallback source not recorded"
            ),
            "fallback_used": rate_record.get("fallback", False),
            "cache_age_hours": rate_record.get("cache_age_hours"),
            "provider_prices": {
                rate.get("name"): rate.get("rate")
                for rate in usable_rates
            },
        })

    return records


def main():
    hotel_data, neighborhood_data, rate_data = load_data()

    check_in = rate_data.get("check_in")
    check_out = rate_data.get("check_out")

    nights = (
        datetime.strptime(check_out, "%Y-%m-%d")
        - datetime.strptime(check_in, "%Y-%m-%d")
    ).days

    if nights <= 0:
        print("Invalid stay dates in the rate data.")
        return

    print(f"\nRate dates: {check_in} to {check_out} ({nights} nights)")

    budget = float(input("Maximum nightly budget in USD: $"))

    month = input("Task 2 comparison month (July or December): ").strip().lower()

    if month not in ["july", "december"]:
        print("Please enter July or December.")
        return

    task2_file = JULY_FILE if month == "july" else DECEMBER_FILE

    task2_data = pd.read_csv(task2_file)

    top5 = (
        task2_data.sort_values("selected_month_average", ascending=False)
        .head(5)["neighborhood"]
        .tolist()
    )

    top5_normalized = set(normalize_neighborhood(name) for name in top5)

    records = build_hotel_records(
        hotel_data, neighborhood_data, rate_data, nights
    )

    df = pd.DataFrame(records)

    if df.empty:
        print("No hotels with usable rates were found.")
        return

    provider_prices = df["provider_prices"].apply(pd.Series)
    provider_prices.columns = [
        str(name) + "_price" for name in provider_prices.columns
    ]

    df = pd.concat(
        [df.drop(columns=["provider_prices"]), provider_prices],
        axis=1
    )

    df = df.sort_values("nightly_price", ascending=True)

    df["within_budget"] = df["nightly_price"] <= budget
    df["outside_task2_top5"] = (
        ~df["normalized_neighborhood"].isin(top5_normalized)
    )

    budget_hotels = df[df["within_budget"]].copy()

    budget_outside_top5 = budget_hotels[
        budget_hotels["outside_task2_top5"]
    ].copy()

    print("\nTask 2 top five:")
    for name in top5:
        print(f" - {name}")

    print(f"\nHotels with usable prices: {len(df)}")
    print(f"Hotels within nightly budget: {len(budget_hotels)}")
    print(
        "Hotels within budget outside Task 2 top five:",
        len(budget_outside_top5)
    )

    df.to_csv(HOTEL_OUTPUT, index=False)

    # Allow the user to select two hotels for nearby comparisons.
    selectable_hotels = sorted(
        records,
        key=lambda hotel: hotel["nightly_price"]
    )

    print("\\nHotels available for nearby comparisons:")
    for index, hotel in enumerate(selectable_hotels, start=1):
        print(
            f"{index}. {hotel['hotel_name']} | "
            f"{hotel['neighborhood']} | "
            f"${hotel['nightly_price']:.2f}/night"
        )

    while True:
        selection = input(
            "\\nEnter the numbers of TWO hotels separated by a comma: "
        )

        try:
            selected_indices = [
                int(value.strip()) - 1
                for value in selection.split(",")
            ]

            if (
                len(selected_indices) != 2
                or len(set(selected_indices)) != 2
                or any(
                    index < 0 or index >= len(selectable_hotels)
                    for index in selected_indices
                )
            ):
                raise ValueError

            unique_recommendations = [
                selectable_hotels[index]
                for index in selected_indices
            ]
            break

        except ValueError:
            print("Please enter two different valid hotel numbers.")

    nearby_records = []

    for base in unique_recommendations:
        for candidate in records:
            if candidate["hotel_key"] == base["hotel_key"]:
                continue

            if (
                base["latitude"] is None
                or base["longitude"] is None
                or candidate["latitude"] is None
                or candidate["longitude"] is None
            ):
                continue

            distance = haversine(
                base["latitude"],
                base["longitude"],
                candidate["latitude"],
                candidate["longitude"],
            )

            if distance <= RADIUS_KM:
                nearby_records.append({
                    "selected_hotel": base["hotel_name"],
                    "selected_hotel_neighborhood": base["neighborhood"],
                    "nearby_hotel": candidate["hotel_name"],
                    "nearby_hotel_neighborhood": candidate["neighborhood"],
                    "distance_km": round(distance, 3),
                    "nightly_price": candidate["nightly_price"],
                    "stay_total": candidate["stay_total"],
                    "cheapest_provider": candidate["cheapest_provider"],
                    "hotel_key": candidate["hotel_key"],
                })

    nearby_df = pd.DataFrame(nearby_records)

    if not nearby_df.empty:
        nearby_df = nearby_df.drop_duplicates(subset=["selected_hotel", "hotel_key"])
        nearby_df = nearby_df.sort_values(
            ["selected_hotel", "nightly_price"]
        )

    nearby_df.to_csv(NEARBY_OUTPUT, index=False)

    print(f"\nSaved: {HOTEL_OUTPUT}")
    print(f"Saved: {NEARBY_OUTPUT}")

    print("\nCheapest hotel within budget:")
    if not budget_hotels.empty:
        print(
            budget_hotels.iloc[0][
                ["hotel_name", "neighborhood", "nightly_price",
                 "cheapest_provider"]
            ].to_string()
        )
    else:
        print("No hotels found within budget.")

    print("\nCheapest hotel within budget outside Task 2 top five:")
    if not budget_outside_top5.empty:
        print(
            budget_outside_top5.iloc[0][
                ["hotel_name", "neighborhood", "nightly_price",
                 "cheapest_provider"]
            ].to_string()
        )
    else:
        print("No hotels found outside Task 2 top five within budget.")

    print(f"\nNearby alternatives found: {len(nearby_df)}")


if __name__ == "__main__":
    main()
