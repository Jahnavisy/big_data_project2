import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from task4.assign_neighborhoods import find_neighborhood
from task4.analyze_hotels import haversine, normalize_neighborhood

ATTRACTION_FILE = "results/t8_attractions_raw.csv"
HOTEL_FILE = "results/t4_hotels.csv"
INCIDENT_FILE = "processed/neighbourhood_month.parquet"
BOUNDARY_FILE = "data/seattle_neighborhoods.geojson"

MONTHS = list(range(1, 13))
BUDGET = 200
NEARBY_RADIUS_KM = 1.0


def load_boundaries():
    with open(BOUNDARY_FILE, "r") as f:
        data = json.load(f)
    return data["features"]


def prepare_incidents(incidents, month, features):
    subset = incidents[
        (incidents["month"] == month)
        & (incidents["year"].isin([2022, 2023, 2024]))
    ].copy()

    def key(name):
        return "".join(ch for ch in str(name).upper() if ch.isalnum())

    alias_to_district = {}
    for feature in features:
        props = feature["properties"]
        district = props["L_HOOD"]
        alias_to_district[key(district)] = district
        for alias in props.get("S_HOOD_ALT_NAMES", "").split(","):
            if alias.strip():
                alias_to_district[key(alias.strip())] = district

    manual = {
        "BALLARD NORTH": "Ballard",
        "BALLARD SOUTH": "Ballard",
        "BITTERLAKE": "Northwest",
        "BRIGHTON/DUNLAP": "Rainier Valley",
        "CENTRAL AREA/SQUIRE PARK": "Central Area",
        "CHINATOWN/INTERNATIONAL DISTRICT": "Downtown",
        "CLAREMONT/RAINIER VISTA": "Rainier Valley",
        "COMMERCIAL DUWAMISH": "Greater Duwamish",
        "COMMERCIAL HARBOR ISLAND": "Greater Duwamish",
        "DOWNTOWN COMMERCIAL": "Downtown",
        "EASTLAKE - EAST": "Cascade",
        "EASTLAKE - WEST": "Cascade",
        "FAUNTLEROY SW": "West Seattle",
        "JUDKINS PARK/NORTH BEACON HILL": "Beacon Hill",
        "LAKECITY": "Lake City",
        "LAKEWOOD/SEWARD PARK": "Seward Park",
        "MADRONA/LESCHI": "Central Area",
        "MONTLAKE/PORTAGE BAY": "Capitol Hill",
        "MORGAN": "West Seattle",
        "ROOSEVELT/RAVENNA": "Northeast",
        "ROXHILL/WESTWOOD/ARBOR HEIGHTS": "Delridge",
        "SANDPOINT": "Northeast",
        "SLU/CASCADE": "Cascade",
        "UNIVERSITY": "University District",
    }

    def district_for_incident(name):
        upper = str(name).upper().strip()
        if upper in manual:
            return manual[upper]
        return alias_to_district.get(key(name))

    subset["district"] = subset["neighborhood"].apply(district_for_incident)
    subset = subset.dropna(subset=["district"])

    annual = subset.groupby(["district", "year"])["total_incidents"].sum()
    district_averages = annual.groupby(level="district").mean().to_dict()
    return {
        normalize_neighborhood(district): value
        for district, value in district_averages.items()
    }


def calculate_attraction_context(attractions, hotels, features, incident_lookup):
    records = []

    for _, attraction in attractions.iterrows():
        neighborhood = find_neighborhood(
            attraction["longitude"],
            attraction["latitude"],
            features,
        )

        # If the point is outside all polygons, use the nearest polygon
        # only when it is within 200 meters.
        if neighborhood == "Unknown":
            from shapely.geometry import Point, shape

            point = Point(
                attraction["longitude"],
                attraction["latitude"],
            )

            nearest_district = None
            nearest_distance_km = float("inf")

            for feature in features:
                polygon = shape(feature["geometry"])
                distance_km = point.distance(polygon) * 111

                if distance_km < nearest_distance_km:
                    nearest_distance_km = distance_km
                    nearest_district = feature["properties"]["L_HOOD"]

            if nearest_distance_km <= 0.2:
                neighborhood = nearest_district

        normalized = normalize_neighborhood(neighborhood)

        nearby = []
        for _, hotel in hotels.iterrows():
            distance = haversine(
                attraction["latitude"],
                attraction["longitude"],
                hotel["latitude"],
                hotel["longitude"],
            )

            if distance <= NEARBY_RADIUS_KM:
                nearby.append({
                    "hotel_name": hotel["hotel_name"],
                    "nightly_price": hotel["nightly_price"],
                    "distance_km": distance,
                })

        nearby.sort(key=lambda h: h["nightly_price"])

        cheapest = nearby[0] if nearby else None

        records.append({
            **attraction.to_dict(),
            "neighborhood": neighborhood,
            "normalized_neighborhood": normalized,
            "avg_monthly_incidents": incident_lookup.get(normalized),
            "nearby_hotel_count": len(nearby),
            "cheapest_nearby_hotel": (
                cheapest["hotel_name"] if cheapest else None
            ),
            "cheapest_nearby_price": (
                cheapest["nightly_price"] if cheapest else None
            ),
            "cheapest_nearby_distance_km": (
                round(cheapest["distance_km"], 3) if cheapest else None
            ),
        })

    return pd.DataFrame(records)


def rank_attractions(df):
    # Convert each factor to a comparable 0-1 score.
    df["incident_score"] = (
        1 - df["avg_monthly_incidents"].rank(pct=True, ascending=True)
    )

    df["hotel_count_score"] = (
        df["nearby_hotel_count"].rank(pct=True, ascending=True)
    )

    df["hotel_price_score"] = (
        1 - df["cheapest_nearby_price"].rank(
            pct=True, ascending=True, na_option="bottom"
        )
    )

    df["wiki_score"] = df["has_wikipedia_or_wikidata"].astype(float)

    df["attraction_rank_score"] = (
        0.25 * df["incident_score"]
        + 0.35 * df["hotel_count_score"]
        + 0.30 * df["hotel_price_score"]
        + 0.10 * df["wiki_score"]
    )

    df = df.sort_values(
        ["attraction_rank_score", "name"],
        ascending=[False, True]
    ).reset_index(drop=True)

    df["rank"] = range(1, len(df) + 1)
    return df


def calculate_neighborhoods(attractions, hotels, incident_lookup):
    attraction_counts = (
        attractions.groupby("normalized_neighborhood")
        .size()
        .rename("attraction_count")
    )

    hotel_stats = hotels.groupby("normalized_neighborhood").agg(
        hotels_within_budget=("nightly_price", lambda s: (s <= BUDGET).sum()),
        median_nightly_price=("nightly_price", "median"),
        hotel_count=("hotel_name", "count"),
    )

    neighborhoods = pd.DataFrame(
        index=sorted(
            set(attraction_counts.index)
            | set(hotel_stats.index)
            | set(incident_lookup.keys())
        )
    )
    neighborhoods.index.name = "normalized_neighborhood"

    neighborhoods = neighborhoods.join(attraction_counts, how="left")
    neighborhoods = neighborhoods.join(hotel_stats, how="left")
    neighborhoods["avg_monthly_incidents"] = pd.Series(incident_lookup)

    neighborhoods = neighborhoods.fillna({
        "attraction_count": 0,
        "hotels_within_budget": 0,
        "hotel_count": 0,
    })

    neighborhoods["attraction_count"] = (
        neighborhoods["attraction_count"].astype(int)
    )
    neighborhoods["hotels_within_budget"] = (
        neighborhoods["hotels_within_budget"].astype(int)
    )
    neighborhoods["hotel_count"] = neighborhoods["hotel_count"].astype(int)

    neighborhoods = neighborhoods.reset_index()

    neighborhoods["attraction_rank"] = neighborhoods[
        "attraction_count"
    ].rank(ascending=False, method="min")

    neighborhoods["incident_rank"] = neighborhoods[
        "avg_monthly_incidents"
    ].rank(ascending=True, method="min", na_option="bottom")

    neighborhoods["budget_hotel_rank"] = neighborhoods[
        "hotels_within_budget"
    ].rank(ascending=False, method="min")

    neighborhoods["median_price_rank"] = neighborhoods[
        "median_nightly_price"
    ].rank(ascending=True, method="min", na_option="bottom")

    neighborhoods["neighborhood_rank_score"] = (
        neighborhoods["attraction_rank"]
        + neighborhoods["incident_rank"]
        + neighborhoods["budget_hotel_rank"]
        + neighborhoods["median_price_rank"]
    )

    neighborhoods = neighborhoods.sort_values(
        ["neighborhood_rank_score", "normalized_neighborhood"]
    ).reset_index(drop=True)

    neighborhoods["rank"] = range(1, len(neighborhoods) + 1)
    return neighborhoods


def main():
    Path("results").mkdir(exist_ok=True)

    attractions = pd.read_csv(ATTRACTION_FILE)
    hotels = pd.read_csv(HOTEL_FILE)
    incidents = pd.read_parquet(INCIDENT_FILE)
    features = load_boundaries()

    hotels = hotels.dropna(
        subset=["latitude", "longitude", "nightly_price"]
    ).copy()

    hotels["normalized_neighborhood"] = (
        hotels["neighborhood"].apply(normalize_neighborhood)
    )

    attractions["has_wikipedia_or_wikidata"] = (
        attractions["has_wikipedia_or_wikidata"].astype(bool)
    )

    for month in MONTHS:
        print(f"\n{'=' * 55}")
        print(f"PROCESSING MONTH: {month}")
        print(f"{'=' * 55}")

        incident_lookup = prepare_incidents(incidents, month, features)

        attraction_context = calculate_attraction_context(
            attractions, hotels, features, incident_lookup
        )

        ranked_attractions = rank_attractions(attraction_context)

        top10 = ranked_attractions.head(10).copy()
        top10["month"] = month

        attraction_output = f"results/t8_attractions_{month}.csv"
        top10.to_csv(attraction_output, index=False)

        neighborhood_data = calculate_neighborhoods(
            attraction_context, hotels, incident_lookup
        )

        top5 = neighborhood_data.head(5).copy()
        top5["month"] = month

        neighborhood_output = f"results/t8_neighbourhoods_{month}.csv"
        top5.to_csv(neighborhood_output, index=False)

        print(f"Attractions mapped: {len(attraction_context)}")
        print(f"Neighborhoods ranked: {len(neighborhood_data)}")
        print(f"Top 10 attractions: {attraction_output}")
        print(f"Top 5 neighborhoods: {neighborhood_output}")

        print("\nTop 10 Attractions:")
        print(top10[[
            "rank", "name", "neighborhood",
            "avg_monthly_incidents", "nearby_hotel_count",
            "cheapest_nearby_hotel", "cheapest_nearby_price",
            "attraction_rank_score"
        ]].to_string(index=False))

        print("\nTop 5 Neighborhoods:")
        print(top5[[
            "rank", "normalized_neighborhood",
            "attraction_count", "avg_monthly_incidents",
            "hotels_within_budget", "median_nightly_price",
            "neighborhood_rank_score"
        ]].to_string(index=False))


if __name__ == "__main__":
    main()
