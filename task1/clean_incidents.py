


""""
# TASK 1: CLEAN SEATTLE INCIDENT DATA

# This script:
# 1. Loads the raw incident data saved as Parquet.
# 2. Removes duplicate incident records.
# 3. Removes missing or invalid incident dates.
# 4. Restricts dates to 2022-2024.
# 5. Removes records with missing neighbourhoods.
# 6. Removes invalid latitude/longitude coordinates.
# 7. Removes incidents outside Seattle's city boundary.
# 8. Saves the cleaned dataset as Parquet.
# 9. Writes a cleaning summary report.
"""


# ------------------------------------------------------------
# SECTION 1: IMPORT LIBRARIES
# ------------------------------------------------------------

from pathlib import Path
import json
import requests

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from shapely.geometry import shape, Point
from shapely.ops import unary_union

from pyspark.sql.types import BooleanType


# ------------------------------------------------------------
# SECTION 2: DEFINE PROJECT PATHS
# ------------------------------------------------------------

# The project root is the main 28-Seattle-GP2 folder.
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Input: raw incident data downloaded in Task 1.
RAW_DATA_PATH = PROJECT_DIR / "raw_data" / "seattle_incidents_2022_2024.parquet"

# Output: cleaned incident dataset.
CLEAN_DATA_PATH = PROJECT_DIR / "processed" / "clean_incidents.parquet"

# Output: cleaning statistics.
SUMMARY_PATH = PROJECT_DIR / "results" / "t1_cleaning_summary.txt"

# Cache: Seattle geographic boundary.
BOUNDARY_CACHE_PATH = PROJECT_DIR / "cache" / "seattle_boundary.geojson"

# Create output directories if they do not already exist.
CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
BOUNDARY_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# SECTION 3: DOWNLOAD OR LOAD SEATTLE'S CITY BOUNDARY
# ------------------------------------------------------------

# We use Seattle's generalized city boundary from ArcGIS.
# This allows us to exclude incidents outside the city boundary.

BOUNDARY_URL = (
    "https://services.arcgis.com/ZOyb2t4B0UYuYNYH/"
    "arcgis/rest/services/Seattle_Area_Polygon/"
    "FeatureServer/0/query"
)

# If the boundary has already been downloaded, reuse the cached copy.
# Otherwise, download it and save it locally.

if BOUNDARY_CACHE_PATH.exists():

    print("Loading cached Seattle geographic boundary...")

    with open(BOUNDARY_CACHE_PATH, "r", encoding="utf-8") as file:
        boundary_geojson = json.load(file)

else:

    print("Downloading Seattle geographic boundary...")

    params = {
        "where": "1=1",
        "outFields": "*",
        "returnGeometry": "true",
        "f": "geojson"
    }

    response = requests.get(
        BOUNDARY_URL,
        params=params,
        timeout=60
    )

    response.raise_for_status()

    boundary_geojson = response.json()

    # Save the downloaded boundary so future runs do not
    # need to download it again.
    with open(BOUNDARY_CACHE_PATH, "w", encoding="utf-8") as file:
        json.dump(boundary_geojson, file)

    print("Boundary downloaded and cached.")


# Convert GeoJSON polygon features into Shapely geometries.
boundary_features = boundary_geojson["features"]

boundary_geometries = [
    shape(feature["geometry"])
    for feature in boundary_features
    if feature.get("geometry") is not None
]

# Combine all boundary polygons into a single geometry.
seattle_boundary = unary_union(boundary_geometries)

print("Seattle geographic boundary loaded successfully.")


# ------------------------------------------------------------
# SECTION 4: CREATE THE SPARK SESSION
# ------------------------------------------------------------

spark = (
    SparkSession.builder
    .appName("SafeStay_Task1_Cleaning")
    .master("local[*]")
    .getOrCreate()
)

# Reduce unnecessary Spark console messages.
spark.sparkContext.setLogLevel("ERROR")


# ------------------------------------------------------------
# SECTION 5: LOAD RAW INCIDENT DATA
# ------------------------------------------------------------

print("\nLoading raw incident data...")

df = spark.read.parquet(str(RAW_DATA_PATH))

# Record the starting number of records.
starting_count = df.count()

print(f"Starting raw records: {starting_count:,}")


# ------------------------------------------------------------
# SECTION 6: REMOVE DUPLICATE INCIDENT RECORDS
# ------------------------------------------------------------

print("\nStep 1: Removing duplicate incident records...")

# offense_id identifies individual offense records.
# We keep one record per offense_id.
df = df.dropDuplicates(["offense_id"])

after_duplicates = df.count()

duplicates_removed = starting_count - after_duplicates

print(f"Rows after duplicate removal: {after_duplicates:,}")
print(f"Duplicate rows removed: {duplicates_removed:,}")


# ------------------------------------------------------------
# SECTION 7: REMOVE MISSING OR INVALID DATES
# ------------------------------------------------------------

print("\nStep 2: Removing missing or invalid dates...")

# Convert offense_date into a Spark timestamp.
# Invalid timestamps will become NULL.
df = df.withColumn(
    "offense_timestamp",
    F.to_timestamp(F.col("offense_date"))
)

# Remove rows that could not be converted into a timestamp.
df = df.filter(F.col("offense_timestamp").isNotNull())

after_dates = df.count()

invalid_dates_removed = after_duplicates - after_dates

print(f"Rows after date validation: {after_dates:,}")
print(f"Rows removed for missing/invalid dates: {invalid_dates_removed:,}")


# ------------------------------------------------------------
# SECTION 8: RESTRICT INCIDENT DATES TO 2022-2024
# ------------------------------------------------------------

print("\nStep 3: Restricting the dataset to 2022-2024...")

# Keep incidents from January 1, 2022 through December 31, 2024.
# The upper bound is January 1, 2025, which is exclusive.

df = df.filter(
    (F.col("offense_timestamp") >= F.lit("2022-01-01")) &
    (F.col("offense_timestamp") < F.lit("2025-01-01"))
)

after_date_range = df.count()

date_range_removed = after_dates - after_date_range

print(f"Rows within 2022-2024: {after_date_range:,}")
print(f"Rows removed outside the date range: {date_range_removed:,}")


# ------------------------------------------------------------
# SECTION 9: REMOVE MISSING NEIGHBOURHOODS
# ------------------------------------------------------------

print("\nStep 4: Removing missing neighbourhoods...")

# Trim whitespace from neighbourhood names.
df = df.withColumn(
    "neighborhood",
    F.trim(F.col("neighborhood"))
)

# Remove missing, empty, or placeholder neighbourhood names.
df = df.filter(
    F.col("neighborhood").isNotNull() &
    (F.col("neighborhood") != "") &
    (F.col("neighborhood") != "-")
)

after_neighborhoods = df.count()

neighborhoods_removed = after_date_range - after_neighborhoods

print(f"Rows after neighbourhood cleaning: {after_neighborhoods:,}")
print(f"Rows removed for missing neighbourhoods: {neighborhoods_removed:,}")


# ------------------------------------------------------------
# SECTION 10: VALIDATE LATITUDE AND LONGITUDE
# ------------------------------------------------------------

print("\nStep 5: Removing invalid coordinates...")

# IMPORTANT:
# Seattle's dataset may contain strings in coordinate columns
# that are not valid numbers.
#
# try_cast safely converts valid numbers to DOUBLE.
# Invalid values become NULL instead of crashing Spark.

df = df.withColumn(
    "latitude",
    F.expr("try_cast(latitude AS DOUBLE)")
)

df = df.withColumn(
    "longitude",
    F.expr("try_cast(longitude AS DOUBLE)")
)

# Remove records with missing or invalid coordinates.
# Also make sure coordinates fall within valid global ranges.
df = df.filter(
    F.col("latitude").isNotNull() &
    F.col("longitude").isNotNull() &
    (F.col("latitude") >= -90) &
    (F.col("latitude") <= 90) &
    (F.col("longitude") >= -180) &
    (F.col("longitude") <= 180)
)

after_coordinates = df.count()

coordinates_removed = after_neighborhoods - after_coordinates

print(f"Rows after coordinate validation: {after_coordinates:,}")
print(f"Rows removed for invalid coordinates: {coordinates_removed:,}")


# ------------------------------------------------------------
# SECTION 11: FILTER INCIDENTS INSIDE SEATTLE
# ------------------------------------------------------------

print("\nStep 6: Removing incidents outside Seattle's boundary...")

# A Shapely UDF checks whether a geographic point is inside
# or on the boundary of Seattle.
#
# Shapely Point uses:
# Point(longitude, latitude)

def is_inside_seattle(longitude, latitude):

    # Missing values are automatically excluded.
    if longitude is None or latitude is None:
        return False

    try:

        point = Point(float(longitude), float(latitude))

        # covers() includes points on the boundary itself.
        return seattle_boundary.covers(point)

    except Exception:

        # Invalid geographic points are excluded.
        return False


# Convert the Python function into a Spark UDF.
inside_boundary_udf = F.udf(
    is_inside_seattle,
    BooleanType()
)

# Keep records whose coordinates fall inside Seattle.
df = df.filter(
    inside_boundary_udf(
        F.col("longitude"),
        F.col("latitude")
    )
)

after_boundary = df.count()

boundary_removed = after_coordinates - after_boundary

print(f"Rows inside Seattle: {after_boundary:,}")
print(f"Rows removed outside Seattle: {boundary_removed:,}")


# ------------------------------------------------------------
# SECTION 12: CALCULATE FINAL CLEANING STATISTICS
# ------------------------------------------------------------

print("\nCalculating final statistics...")

# Count the distinct neighbourhoods in the cleaned dataset.
neighborhood_count = df.select("neighborhood").distinct().count()

# Get the minimum and maximum cleaned incident dates.
date_stats = df.select(
    F.min("offense_timestamp").alias("minimum_date"),
    F.max("offense_timestamp").alias("maximum_date")
).collect()[0]

minimum_date = date_stats["minimum_date"]
maximum_date = date_stats["maximum_date"]


# ------------------------------------------------------------
# SECTION 13: SAVE CLEANED INCIDENT DATA
# ------------------------------------------------------------

print("\nSaving cleaned incident dataset...")

# Remove the original string date column and retain the
# validated timestamp column for future Spark processing.
df = df.drop("offense_date")

# Rename the validated timestamp to offense_date.
df = df.withColumnRenamed(
    "offense_timestamp",
    "offense_date"
)

# Save as Parquet for use in the remaining tasks.
df.write.mode("overwrite").parquet(str(CLEAN_DATA_PATH))

print(f"Cleaned Parquet saved to: {CLEAN_DATA_PATH}")


# ------------------------------------------------------------
# SECTION 14: WRITE CLEANING SUMMARY REPORT
# ------------------------------------------------------------

# Calculate the number of records removed during cleaning.
total_removed = starting_count - after_boundary

# Prepare the cleaning report.
report = f"""
SAFEStay - TASK 1 CLEANING SUMMARY
==================================

Dataset: Seattle incident reports
Date range: January 1, 2022 - December 31, 2024

CLEANING PROCESS

Starting raw records: {starting_count:,}

Step 1 - Duplicate removal:
Records remaining: {after_duplicates:,}
Records removed: {duplicates_removed:,}

Step 2 - Date validation:
Records remaining: {after_dates:,}
Records removed: {invalid_dates_removed:,}

Step 3 - Date range restriction:
Records remaining: {after_date_range:,}
Records removed: {date_range_removed:,}

Step 4 - Neighbourhood validation:
Records remaining: {after_neighborhoods:,}
Records removed: {neighborhoods_removed:,}

Step 5 - Coordinate validation:
Records remaining: {after_coordinates:,}
Records removed: {coordinates_removed:,}

Step 6 - Seattle boundary validation:
Records remaining: {after_boundary:,}
Records removed: {boundary_removed:,}

FINAL RESULTS

Total records removed: {total_removed:,}
Total cleaned records: {after_boundary:,}
Distinct neighbourhoods: {neighborhood_count:,}
Minimum incident date: {minimum_date}
Maximum incident date: {maximum_date}

Cleaned dataset:
{CLEAN_DATA_PATH}
"""

# Write the report to a text file.
with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
    file.write(report)

print(f"Cleaning report saved to: {SUMMARY_PATH}")


# ------------------------------------------------------------
# SECTION 15: DISPLAY FINAL RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("TASK 1 CLEANING COMPLETED")
print("=" * 60)

print(f"Starting records: {starting_count:,}")
print(f"Cleaned records: {after_boundary:,}")
print(f"Total records removed: {total_removed:,}")
print(f"Distinct neighbourhoods: {neighborhood_count:,}")
print(f"Date range: {minimum_date} to {maximum_date}")

print("\nSample cleaned records:")
df.show(10, truncate=False)

print("\nCleaning report:")
print(report)

# Stop the Spark session when processing is finished.
spark.stop()

print("\nSpark session stopped.")
print("Cleaning script finished successfully.")
