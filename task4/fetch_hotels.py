

"""
TASK 4: FETCH HOTEL PRICES
CS4371 Group Project 2 - SafeStay

Sources:
1. Xotelo (primary)
2. SerpApi Google Hotels (backup)
3. Local cache (last resort)
"""

import json
import time
import argparse
import os
import re
from pathlib import Path
from datetime import datetime
import requests
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
HOTELS_FILE = BASE_DIR / "cache" / "task4" / "seattle_hotels.json"
CACHE_DIR = BASE_DIR / "cache" / "task4" / "rates"
OUTPUT_FILE = BASE_DIR / "cache" / "task4" / "seattle_rates.json"

CACHE_DIR.mkdir(parents=True, exist_ok=True)


def load_hotels():
    with open(HOTELS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)["hotels"]


def cache_age(cached):
    retrieved_at = cached.get("retrieved_at")

    if not retrieved_at:
        return None

    try:
        retrieved = datetime.fromisoformat(retrieved_at)
        return round((datetime.now() - retrieved).total_seconds() / 3600, 2)
    except (ValueError, TypeError):
        return None


def normalize_name(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def fetch_serpapi(hotel, check_in, check_out, guests=2):
    api_key = os.getenv("SERPAPI_API_KEY") or os.getenv("SERPAPI_KEY")

    if not api_key:
        raise ValueError("SerpApi key not found in .env")

    params = {
        "engine": "google_hotels",
        "q": f"{hotel.get('name')} Seattle",
        "check_in_date": check_in,
        "check_out_date": check_out,
        "adults": guests,
        "currency": "USD",
        "gl": "us",
        "hl": "en",
        "api_key": api_key,
    }

    response = requests.get(
        "https://serpapi.com/search.json",
        params=params,
        timeout=45,
    )
    response.raise_for_status()
    data = response.json()

    if data.get("error"):
        raise ValueError(data["error"])

    hotels = data.get("properties", [])
    target = normalize_name(hotel.get("name", ""))

    match = next(
        (
            item for item in hotels
            if normalize_name(item.get("name", "")) == target
        ),
        None,
    )

    if match is None:
        raise ValueError(
            f"Hotel not matched in SerpApi results: {hotel.get('name')}"
        )

    rates = []

    for price in match.get("prices", []):
        rate = price.get("rate_per_night", {})
        amount = rate.get("extracted_price")

        if amount is None:
            amount = rate.get("extracted_lowest")

        if amount is not None:
            rates.append({
                "name": price.get("source", "SerpApi"),
                "rate": amount,
            })

    # If Google Hotels only provides the overall nightly rate
    if not rates:
        rate = match.get("rate_per_night", {})
        amount = rate.get("extracted_price")

        if amount is None:
            amount = rate.get("extracted_lowest")

        if amount is not None:
            rates.append({
                "name": "SerpApi Google Hotels",
                "rate": amount,
            })

    if not rates:
        raise ValueError("SerpApi returned no usable nightly prices")

    return {
        "error": None,
        "result": {
            "chk_in": check_in,
            "chk_out": check_out,
            "currency": "USD",
            "rates": rates,
        },
    }


def fetch_rate(hotel, check_in, check_out, guests=2):
    hotel_key = hotel.get("key")

    guest_suffix = f"_g{guests}" if guests != 2 else ""
    cache_file = CACHE_DIR / (
        f"{hotel_key}_{check_in}_{check_out}{guest_suffix}.json"
    )

    cached = None

    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as file:
                cached = json.load(file)
        except (json.JSONDecodeError, OSError):
            print("Warning: Existing cache could not be read.")

    # PRIMARY SOURCE: Xotelo
    url = "https://data.xotelo.com/api/rates"
    params = {
        "hotel_key": hotel_key,
        "chk_in": check_in,
        "chk_out": check_out,
    }

    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        result = response.json()

        if result.get("error"):
            raise ValueError(f"Xotelo error: {result['error']}")

        fresh_data = {
            "retrieved_at": datetime.now().isoformat(),
            "hotel_name": hotel.get("name"),
            "hotel_key": hotel_key,
            "check_in": check_in,
            "check_out": check_out,
            "guests": guests,
            "response": result,
            "fallback": False,
            "source": "Xotelo",
            "cache_age_hours": 0,
        }

        with open(cache_file, "w", encoding="utf-8") as file:
            json.dump(fresh_data, file, indent=2)

        return fresh_data

    except Exception as xotelo_error:
        print(f"Xotelo failed for {hotel.get('name')}: {xotelo_error}")

    # BACKUP SOURCE: SerpApi
    try:
        result = fetch_serpapi(hotel, check_in, check_out, guests)

        fresh_data = {
            "retrieved_at": datetime.now().isoformat(),
            "hotel_name": hotel.get("name"),
            "hotel_key": hotel_key,
            "check_in": check_in,
            "check_out": check_out,
            "guests": guests,
            "response": result,
            "fallback": True,
            "source": "SerpApi Google Hotels",
            "cache_age_hours": 0,
        }

        with open(cache_file, "w", encoding="utf-8") as file:
            json.dump(fresh_data, file, indent=2)

        print("Recovered rates using SerpApi.")
        return fresh_data

    except Exception as serp_error:
        print(f"SerpApi failed for {hotel.get('name')}: {serp_error}")

    # LAST RESORT: LOCAL CACHE
    if cached:
        age = cache_age(cached)
        cached["fallback"] = True
        cached["source"] = cached.get("source", "Local cache")
        cached["cache_age_hours"] = age

        age_label = f"{age} hours old" if age is not None else "age unknown"

        print(f"Using cached rates ({age_label}).")
        return cached

    print("No cached rates available for this hotel.")

    return {
        "hotel_name": hotel.get("name"),
        "hotel_key": hotel_key,
        "check_in": check_in,
        "check_out": check_out,
        "guests": guests,
        "retrieved_at": None,
        "fallback": False,
        "source": None,
        "cache_age_hours": None,
        "error": "Both live sources failed and no cached rates exist.",
        "response": None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-in", default="2027-01-15")
    parser.add_argument("--check-out", default="2027-01-17")
    parser.add_argument("--guests", type=int, default=2)
    parser.add_argument("--limit", type=int, default=60)
    args = parser.parse_args()

    if args.guests < 1:
        parser.error("--guests must be at least 1")

    hotels = load_hotels()[:args.limit]
    all_rates = []

    print(f"Fetching rates for {len(hotels)} hotels...")
    print(f"Stay: {args.check_in} to {args.check_out}")
    print(f"Guests: {args.guests}")

    for index, hotel in enumerate(hotels):
        print(f"[{index + 1}/{len(hotels)}] {hotel.get('name')}")

        result = fetch_rate(
            hotel,
            args.check_in,
            args.check_out,
            args.guests,
        )
        all_rates.append(result)

        if index < len(hotels) - 1:
            time.sleep(1)

    output = {
        "retrieved_at": datetime.now().isoformat(),
        "check_in": args.check_in,
        "check_out": args.check_out,
        "guests": args.guests,
        "hotel_count": len(all_rates),
        "rates": all_rates,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    serpapi_count = sum(
        1 for rate in all_rates
        if rate.get("source") == "SerpApi Google Hotels"
    )

    cache_count = sum(
        1 for rate in all_rates
        if rate.get("source") == "Local cache"
    )

    failed_count = sum(
        1 for rate in all_rates
        if rate.get("response") is None
    )

    print(f"\nCompleted: {len(all_rates)} hotels")
    print(f"SerpApi responses: {serpapi_count}")
    print(f"Local cache responses: {cache_count}")
    print(f"Hotels without usable responses: {failed_count}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()