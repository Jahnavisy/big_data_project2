

"""
# TASK 4: FETCH HOTEL PRICES
# CS4371 Group Project 2 - SafeStay
#
# This script:
# 1. Loads the Seattle hotel list.
# 2. Fetches rates from Xotelo for each hotel.
# 3. Saves successful responses in a local cache.
# 4. Uses cached rates when a request fails and labels their age.
# 5. Waits between requests to respect the API.
# 6. Saves collected hotel prices for further analysis.
"""

import json
import time
import argparse
from pathlib import Path
from datetime import datetime
import re
import difflib
import requests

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
        age = datetime.now() - retrieved
        return round(age.total_seconds() / 3600, 2)
    except (ValueError, TypeError):
        return None


def fetch_rate(hotel, check_in, check_out, guests=2):
    hotel_key = hotel.get("key")
    cache_file = CACHE_DIR / f"{hotel_key}_{check_in}_{check_out}.json"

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

        xotelo_rates = result.get("result", {}).get("rates", [])

        if not xotelo_rates:
            raise ValueError("Xotelo returned no available rates.")       
       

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

    except Exception as error:
        print(f"Xotelo failed for {hotel.get('name')}: {error}")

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

    except Exception as error:
        print(f"SerpApi failed for {hotel.get('name')}: {error}")

    # LAST RESORT: LOCAL CACHE
    if cached:
        age = cache_age(cached)
        cached["fallback"] = True
        cached["cache_age_hours"] = age

        age_label = (
            f"{age} hours old" if age is not None
            else "age unknown"
        )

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
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--guests", type=int, default=2)
    parser.add_argument(
        "--central-area-only",
        action="store_true",
        help="Fetch rates for all Central Area hotels and merge usable results.",
    )
    parser.add_argument(
        "--central-area-missing-only",
        action="store_true",
        help="Fetch only Central Area hotels without usable saved nightly rates.",
    )
    args = parser.parse_args()

    if args.guests < 1:
        parser.error("--guests must be at least 1")

    all_hotels = load_hotels()

    central_mode = args.central_area_only or args.central_area_missing_only

    if central_mode:
        assignments_file = (
            BASE_DIR / "cache" / "task4" / "hotels_with_neighborhoods.json"
        )

        with open(assignments_file, "r", encoding="utf-8") as file:
            assignments = json.load(file)

        central_keys = {
            item["key"]
            for item in assignments
            if item.get("neighborhood") == "Central Area"
        }

        central_hotels = [
            hotel for hotel in all_hotels
            if hotel.get("key") in central_keys
        ]

        if not central_hotels:
            raise SystemExit("No Central Area hotels found. Nothing was fetched.")

        if args.central_area_missing_only:
            existing_rates = []
            if OUTPUT_FILE.exists():
                with open(OUTPUT_FILE, "r", encoding="utf-8") as file:
                    existing_data_for_filter = json.load(file)
                existing_rates = existing_data_for_filter.get("rates", [])

            def has_usable_rates(rate_record):
                response_data = rate_record.get("response") or {}
                result_data = response_data.get("result") or {}
                return bool(result_data.get("rates"))

            hotels = []
            for hotel in central_hotels:
                matching_records = [
                    rate for rate in existing_rates
                    if rate.get("hotel_key") == hotel.get("key")
                    and rate.get("check_in", args.check_in) == args.check_in
                    and rate.get("check_out", args.check_out) == args.check_out
                    and rate.get("guests", args.guests) == args.guests
                ]

                if not any(has_usable_rates(rate) for rate in matching_records):
                    hotels.append(hotel)

            print("CENTRAL AREA MISSING-RATES MODE")
            print("Central Area hotels with usable saved prices will be skipped.")
        else:
            hotels = central_hotels
            print("CENTRAL AREA-ONLY MODE")

        if not hotels:
            raise SystemExit(
                "All Central Area hotels already have usable saved rates. "
                "Nothing needs to be fetched."
            )
    else:
        hotels = all_hotels[:args.limit]

    all_rates = []

    print(f"Fetching rates for {len(hotels)} hotels...")
    print(f"Stay: {args.check_in} to {args.check_out}")
    print(f"Guests: {args.guests}")

    for index, hotel in enumerate(hotels):
        print(f"[{index + 1}/{len(hotels)}] {hotel.get('name')}")

        result = fetch_rate(
            hotel, args.check_in, args.check_out, args.guests
        )
        all_rates.append(result)

        if index < len(hotels) - 1:
            time.sleep(1)

    if central_mode:
        # Load existing results so usable new rates can be added safely.
        if OUTPUT_FILE.exists():
            with open(OUTPUT_FILE, "r", encoding="utf-8") as file:
                existing_data = json.load(file)
            existing_rates = existing_data.get("rates", [])
        else:
            existing_data = {}
            existing_rates = []

        merged = {}

        for rate in existing_rates:
            key = (
                rate.get("hotel_key"),
                rate.get("check_in", args.check_in),
                rate.get("check_out", args.check_out),
                rate.get("guests", args.guests),
            )
            merged[key] = rate

        added_or_updated = 0

        for rate in all_rates:
            # Only replace/add records that contain at least one nightly price.
            response_data = rate.get("response") or {}
            result_data = response_data.get("result") or {}
            usable_prices = result_data.get("rates") or []

            if rate.get("error") or not usable_prices:
                print(
                    f"Preserving existing record; no usable nightly prices: "
                    f"{rate.get('hotel_name')}"
                )
                continue

            key = (
                rate.get("hotel_key"),
                rate.get("check_in", args.check_in),
                rate.get("check_out", args.check_out),
                rate.get("guests", args.guests),
            )
            merged[key] = rate
            added_or_updated += 1

        final_rates = list(merged.values())

        output = {
            **existing_data,
            "retrieved_at": datetime.now().isoformat(),
            "check_in": args.check_in,
            "check_out": args.check_out,
            "guests": args.guests,
            "hotel_count": len(final_rates),
            "rates": final_rates,
        }

        print(f"Existing records preserved: {len(existing_rates)}")
        print(f"Usable Central Area results merged: {added_or_updated}")
        print(f"Total records after merge: {len(final_rates)}")

    else:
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

    fallback_count = sum(
        1 for rate in all_rates if rate.get("fallback")
    )

    failed_count = sum(
        1 for rate in all_rates if rate.get("response") is None
    )

    print(f"\nCompleted: {len(all_rates)} hotels")
    print(f"Cached fallback responses: {fallback_count}")
    print(f"Hotels without usable responses: {failed_count}")
    print(f"Saved to: {OUTPUT_FILE}")


# SERPAPI BACKUP SOURCE
import os
import re
from dotenv import load_dotenv

load_dotenv()


def normalize_name(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def fetch_serpapi(hotel, check_in, check_out, guests=2):
    api_key = os.getenv("SERPAPI_API_KEY") or os.getenv("SERPAPI_KEY")

    if not api_key:
        raise ValueError("SerpApi key not found in .env")

    hotel_name = hotel.get("name", "").strip()

    def search(query):
        params = {
            "engine": "google_hotels",
            "q": query,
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

        return data.get("properties", [])

    def score_name(target, candidate):
        target_norm = normalize_name(target)
        candidate_norm = normalize_name(candidate)

        if target_norm == candidate_norm:
            return 1.0

        similarity = difflib.SequenceMatcher(
            None, target_norm, candidate_norm
        ).ratio()

        ignored = {"hotel", "seattle", "by", "the", "at", "and"}

        target_tokens = {
            t for t in re.findall(r"[a-z0-9]+", target.lower())
            if t not in ignored
        }
        candidate_tokens = {
            t for t in re.findall(r"[a-z0-9]+", candidate.lower())
            if t not in ignored
        }

        if not target_tokens:
            return similarity

        overlap = len(target_tokens & candidate_tokens) / len(target_tokens)

        return max(similarity, overlap)

    # First search using the full hotel name.
    properties = search(f"{hotel_name} Seattle")

    # If the first search does not find a suitable match, retry
    # using the hotel name without the city suffix.
    match = None

    if properties:
        scored = [
            (score_name(hotel_name, item.get("name", "")), item)
            for item in properties
        ]
        scored.sort(key=lambda x: x[0], reverse=True)

        if scored and scored[0][0] >= 0.80:
            match = scored[0][1]

    # Only use a second request if the first search failed to match.
    if match is None:
        properties = search("Hotels in Seattle")

        scored = [
            (score_name(hotel_name, item.get("name", "")), item)
            for item in properties
        ]
        scored.sort(key=lambda x: x[0], reverse=True)

        if scored and scored[0][0] >= 0.80:
            match = scored[0][1]

    if match is None:
        raise ValueError(
            f"No sufficiently reliable SerpApi hotel match for: {hotel_name}"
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

    print(f"SerpApi matched: {hotel_name} -> {match.get('name')}")

    return {
        "error": None,
        "result": {
            "chk_in": check_in,
            "chk_out": check_out,
            "currency": "USD",
            "rates": rates,
        },
    }


if __name__ == "__main__":
    main()
