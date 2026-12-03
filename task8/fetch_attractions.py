import json
import time
from pathlib import Path

import pandas as pd
import requests

# Seattle bounding box: south, west, north, east
BBOX = (47.495, -122.436, 47.734, -122.235)

CACHE_FILE = Path("cache/task8/overpass_seattle.json")
OUTPUT_FILE = Path("results/t8_attractions_raw.csv")

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

QUERY = """
[out:json][timeout:90];
(
  node["tourism"~"museum|gallery|attraction|viewpoint|zoo|aquarium|theme_park"](47.495,-122.436,47.734,-122.235);
  way["tourism"~"museum|gallery|attraction|viewpoint|zoo|aquarium|theme_park"](47.495,-122.436,47.734,-122.235);
  relation["tourism"~"museum|gallery|attraction|viewpoint|zoo|aquarium|theme_park"](47.495,-122.436,47.734,-122.235);

  node["leisure"="park"]["name"](47.495,-122.436,47.734,-122.235);
  way["leisure"="park"]["name"](47.495,-122.436,47.734,-122.235);
  relation["leisure"="park"]["name"](47.495,-122.436,47.734,-122.235);
);
out center tags;
"""

def fetch_data():
    if CACHE_FILE.exists():
        print(f"Using cached Overpass response: {CACHE_FILE}")
        with open(CACHE_FILE, "r") as f:
            return json.load(f)

    print("Fetching attractions from OpenStreetMap Overpass API...")
    headers = {
        "User-Agent": "SafeStay-CS4371-GroupProject2/1.0 (student project)"
    }
    response = requests.post(
        OVERPASS_URL,
        data={"data": QUERY},
        headers=headers,
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()

    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    cached_data = {
        "retrieved_at": time.strftime(
            "%Y-%m-%dT%H:%M:%S", time.localtime()
        ),
        "data": data,
    }
    with open(CACHE_FILE, "w") as f:
        json.dump(cached_data, f, indent=2)
    return cached_data

def extract_attractions(data):
    records = []
    seen = set()

    for element in data.get("elements", []):
        tags = element.get("tags", {})
        name = tags.get("name")
        if not name:
            continue

        if element["type"] == "node":
            latitude = element.get("lat")
            longitude = element.get("lon")
        else:
            center = element.get("center", {})
            latitude = center.get("lat")
            longitude = center.get("lon")

        if latitude is None or longitude is None:
            continue

        osm_id = f'{element["type"]}_{element["id"]}'
        if osm_id in seen:
            continue
        seen.add(osm_id)

        tourism = tags.get("tourism", "")
        leisure = tags.get("leisure", "")
        category = tourism if tourism else leisure
        wikipedia = tags.get("wikipedia", "")
        wikidata = tags.get("wikidata", "")

        records.append({
            "osm_id": osm_id,
            "name": name,
            "category": category,
            "latitude": latitude,
            "longitude": longitude,
            "wikipedia": wikipedia,
            "wikidata": wikidata,
            "has_wikipedia_or_wikidata": bool(wikipedia or wikidata),
        })

    return records

def main():
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    cached_data = fetch_data()
    raw_data = cached_data.get("data", cached_data)
    attractions = extract_attractions(raw_data)

    df = pd.DataFrame(attractions)
    if df.empty:
        print("No attractions found.")
        return

    df = df.sort_values("name").reset_index(drop=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\n=== ATTRACTION FETCH SUMMARY ===")
    print(f"Attractions with names and coordinates: {len(df)}")
    print(f"With Wikipedia/Wikidata: {df['has_wikipedia_or_wikidata'].sum()}")
    print(f"Without Wikipedia/Wikidata: {(~df['has_wikipedia_or_wikidata']).sum()}")
    print(f"Categories: {df['category'].nunique()}")
    print(f"Output: {OUTPUT_FILE}")
    print("\nSample:")
    print(df.head(10).to_string(index=False))

if __name__ == "__main__":
    main()
