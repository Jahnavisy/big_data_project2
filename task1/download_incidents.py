

"""
Task 1: Incident Data Pipeline with Spark

This Script:
1. Download Seattle police incident data for 2022-2024.
2. Use API pagination ($limit and $offset).
3. Cache each API page to avoid repeated downloads.
4. Save the downloaded data as JSONL and raw Parquet.

This script performs INGESTION ONLY.
Data cleaning, classification, and aggregation will be handled
in separate scripts.
"""

# ============================================================
# SECTION 1: IMPORT LIBRARIES
# ============================================================

# requests allows us to send requests to the city's open-data API.
import requests

# json allows us to save downloaded records as JSON.
import json

# time allows us to pause between API requests.
import time

# Path helps us create and locate project files consistently.
from pathlib import Path

# Spark is used to read the raw data and save it as Parquet.
from pyspark.sql import SparkSession


# ============================================================
# SECTION 2: DEFINE PROJECT PATHS AND API SETTINGS
# ============================================================

# Find the root directory of our project.
# This script is located inside the task1 folder, so we move up one level.
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Store cached API pages so we do not repeatedly download them.
CACHE_DIR = PROJECT_DIR / "cache" / "task1_api_pages"

# Folder for the original downloaded dataset.
RAW_DIR = PROJECT_DIR / "raw_data"

# Create both folders if they do not already exist.
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Seattle's official police incident dataset on the Socrata open-data portal.
API_URL = "https://data.seattle.gov/resource/tazs-3rd5.json"

# Restrict our download to incidents occurring during 2022-2024.
# The upper bound is January 1, 2025, exclusive, so December 31, 2024,
# is included in the requested date range.
WHERE_CLAUSE = (
    "offense_date >= '2022-01-01T00:00:00' "
    "AND offense_date < '2025-01-01T00:00:00'"
)

# Socrata supports paginated requests through $limit and $offset.
# 50,000 is the maximum page size commonly supported by Socrata.
PAGE_SIZE = 50000

# Optional API token.
# We will use an environment variable if we register for an app token.
# If no token is available yet, the script can still attempt the request.
import os

APP_TOKEN = os.getenv("SOCRATA_APP_TOKEN")

# Create a request header identifying our project.
HEADERS = {
    "User-Agent": "CS4371-Group28-Seattle-GP2/1.0"
}

# Include the app token if it has been provided.
if APP_TOKEN:
    HEADERS["X-App-Token"] = APP_TOKEN


# ============================================================
# SECTION 3: DOWNLOAD DATA USING API PAGINATION
# ============================================================

# We will collect every downloaded page into this list.
all_records = []

# Start with the first page.
offset = 0

# Keep downloading pages until the API has no more records.
while True:

    # Each page gets its own cache file.
    # For example: page_0.json, page_50000.json, etc.
    cache_file = CACHE_DIR / f"page_{offset}.json"

    # --------------------------------------------------------
    # STEP 3A: USE THE CACHE IF THIS PAGE WAS ALREADY DOWNLOADED
    # --------------------------------------------------------

    if cache_file.exists():

        print(f"Loading cached API page at offset {offset}...")

        # Read the previously downloaded records from disk.
        with open(cache_file, "r", encoding="utf-8") as file:
            page_records = json.load(file)

    # --------------------------------------------------------
    # STEP 3B: DOWNLOAD THE PAGE IF IT IS NOT CACHED
    # --------------------------------------------------------

    else:

        print(f"Downloading API page at offset {offset}...")

        # Define the API parameters for this page.
        params = {
            "$where": WHERE_CLAUSE,
            "$limit": PAGE_SIZE,
            "$offset": offset,

            # Order the records consistently so pagination is predictable.
            # The second field helps break ties in offense_date.
            "$order": "offense_date ASC, offense_id ASC"
        }

        # Send the API request.
        response = requests.get(
            API_URL,
            params=params,
            headers=HEADERS,
            timeout=120
        )

        # Raise an error if the API request was unsuccessful.
        response.raise_for_status()

        # Convert the API response into Python records.
        page_records = response.json()

        # Save the downloaded page to our cache.
        with open(cache_file, "w", encoding="utf-8") as file:
            json.dump(page_records, file)

        # Pause before the next request to respect the API service.
        time.sleep(1)

    # --------------------------------------------------------
    # STEP 3C: CHECK WHETHER THERE ARE MORE RECORDS
    # --------------------------------------------------------

    # If the page is empty, there are no more records to download.
    if not page_records:
        print("No additional records returned. Download complete.")
        break

    # Add the current page to our complete dataset.
    all_records.extend(page_records)

    # Report progress.
    print(
        f"Page completed. Records collected so far: "
        f"{len(all_records):,}"
    )

    # Move to the next page.
    offset += PAGE_SIZE

    # A page containing fewer records than our limit is the last page.
    if len(page_records) < PAGE_SIZE:
        print("Reached the final page.")
        break


# ============================================================
# SECTION 4: SAVE THE COMPLETE RAW DATASET AS JSONL
# ============================================================

# Define the output file for the downloaded records.
jsonl_file = RAW_DIR / "seattle_incidents_2022_2024.jsonl"

print("\nSaving downloaded records as JSON Lines...")

# JSON Lines stores one JSON object per line.
# This format allows Spark to read the records efficiently.
with open(jsonl_file, "w", encoding="utf-8") as file:

    # Write every incident as an individual line.
    for record in all_records:
        file.write(json.dumps(record) + "\n")

print(f"JSONL saved to: {jsonl_file}")
print(f"Total downloaded records: {len(all_records):,}")


# ============================================================
# SECTION 5: CREATE A SPARK SESSION
# ============================================================

# SparkSession is the main entry point for working with Spark DataFrames.
spark = (
    SparkSession.builder
    .appName("CS4371-GP2-Seattle-Task1-Ingestion")
    .getOrCreate()
)

# Reduce Spark's console logging to warnings and errors.
spark.sparkContext.setLogLevel("WARN")


# ============================================================
# SECTION 6: LOAD RAW JSONL DATA INTO SPARK
# ============================================================

print("\nLoading downloaded records into Spark...")

# Read the JSON Lines file using Spark.
raw_df = spark.read.json(str(jsonl_file))

# Count the raw records Spark successfully loaded.
raw_count = raw_df.count()

# Display the raw dataset's column names.
print("\nRaw dataset columns:")
print(raw_df.columns)

# Display the total number of records.
print(f"\nSpark raw record count: {raw_count:,}")

# Display a few records so we can inspect the dataset.
raw_df.show(5, truncate=False)


# ============================================================
# SECTION 7: SAVE THE RAW DATA AS PARQUET
# ============================================================

# Define the Parquet output location.
raw_parquet = RAW_DIR / "seattle_incidents_2022_2024.parquet"

print("\nSaving raw Spark dataset as Parquet...")

# Save the original, uncleaned dataset in Parquet format.
# Overwrite is used in case we rerun this ingestion script.
raw_df.write.mode("overwrite").parquet(str(raw_parquet))

print(f"Raw Parquet saved to: {raw_parquet}")


# ============================================================
# SECTION 8: FINISH
# ============================================================

# Shut down Spark properly when the script finishes.
spark.stop()

print("\n==============================================")
print("TASK 1 INGESTION COMPLETED")
print("==============================================")
print(f"Downloaded records: {len(all_records):,}")
print(f"Spark raw records: {raw_count:,}")
print(f"Raw Parquet location: {raw_parquet}")
print("==============================================")
