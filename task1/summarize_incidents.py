


"""
Task 1: Classify Seattle incidents and create monthly neighbourhood summaries.

Input:
    processed/clean_incidents.parquet

Outputs:
    processed/neighbourhood_month.parquet
    results/t1_summary.txt

This script:
1. Classifies incidents into Persons, Property, and Other.
2. Aggregates incident counts by neighbourhood, year, and month.
3. Calculates the top three offence subcategories per neighbourhood/month.
4. Produces the final Task 1 summary report.
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window


# ------------------------------------------------------------
# 1. START SPARK
# ------------------------------------------------------------

spark = (
    SparkSession.builder
    .appName("SeattleTask1Summary")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


# ------------------------------------------------------------
# 2. LOAD THE CLEANED INCIDENT DATA
# ------------------------------------------------------------

df = spark.read.parquet("processed/clean_incidents.parquet")

# Record the number of cleaned incidents before classification.
cleaned_count = df.count()


# ------------------------------------------------------------
# 3. CLASSIFY EACH INCIDENT
# ------------------------------------------------------------

# Use Seattle's existing NIBRS crime-against category.
# PERSON   -> Crimes Against Persons
# PROPERTY -> Crimes Against Property
# Everything else -> Other

df = df.withColumn(
    "crime_class",
    F.when(
        F.col("nibrs_crime_against_category") == "PERSON",
        "Crimes Against Persons"
    )
    .when(
        F.col("nibrs_crime_against_category") == "PROPERTY",
        "Crimes Against Property"
    )
    .otherwise("Other")
)


# ------------------------------------------------------------
# 4. EXTRACT YEAR AND MONTH
# ------------------------------------------------------------

# offense_date was parsed and validated during cleaning.

df = df.withColumn(
    "year",
    F.year("offense_date")
).withColumn(
    "month",
    F.month("offense_date")
)


# ------------------------------------------------------------
# 5. AGGREGATE INCIDENT COUNTS BY NEIGHBOURHOOD/MONTH
# ------------------------------------------------------------

# Each row in this summary will represent one neighbourhood,
# one year, and one month.

monthly = df.groupBy(
    "neighborhood",
    "year",
    "month"
).agg(
    F.count("*").alias("total_incidents"),

    F.sum(
        F.when(
            F.col("crime_class") == "Crimes Against Persons", 1
        ).otherwise(0)
    ).alias("crimes_against_persons"),

    F.sum(
        F.when(
            F.col("crime_class") == "Crimes Against Property", 1
        ).otherwise(0)
    ).alias("crimes_against_property"),

    F.sum(
        F.when(
            F.col("crime_class") == "Other", 1
        ).otherwise(0)
    ).alias("other_incidents")
)


# ------------------------------------------------------------
# 6. FIND THE TOP THREE OFFENCE SUBCATEGORIES
# ------------------------------------------------------------

# Count each offence subcategory within every neighbourhood/month.

offense_counts = df.groupBy(
    "neighborhood",
    "year",
    "month",
    "offense_sub_category"
).agg(
    F.count("*").alias("offense_count")
)

# Rank offence subcategories within each neighbourhood/month.
# The most frequent subcategory receives rank 1.

ranking_window = Window.partitionBy(
    "neighborhood",
    "year",
    "month"
).orderBy(
    F.desc("offense_count"),
    F.asc("offense_sub_category")
)

ranked_offenses = offense_counts.withColumn(
    "offense_rank",
    F.row_number().over(ranking_window)
)

# Keep only the top three offence subcategories.

top_three = ranked_offenses.filter(
    F.col("offense_rank") <= 3
)

# Format each offence as its name and count.
# Example: BURGLARY (120)

top_three = top_three.withColumn(
    "offense_description",
    F.concat(
        F.col("offense_sub_category"),
        F.lit(" ("),
        F.col("offense_count"),
        F.lit(")")
    )
)

# Combine the three ranked offences into a single column.
top_three_summary = top_three.groupBy(
    "neighborhood",
    "year",
    "month"
).agg(
    F.concat_ws(
        "; ",
        F.collect_list("offense_description")
    ).alias("top_3_offense_types")
)


# ------------------------------------------------------------
# 7. JOIN MONTHLY COUNTS WITH TOP THREE OFFENCES
# ------------------------------------------------------------

final_summary = monthly.join(
    top_three_summary,
    on=["neighborhood", "year", "month"],
    how="left"
)

# Sort the output for readability.

final_summary = final_summary.orderBy(
    "neighborhood",
    "year",
    "month"
)


# ------------------------------------------------------------
# 8. SAVE THE MONTHLY SUMMARY AS PARQUET
# ------------------------------------------------------------

final_summary.write.mode("overwrite").parquet(
    "processed/neighbourhood_month.parquet"
)

# Count summary rows and neighbourhoods for the final report.

summary_rows = final_summary.count()

neighborhood_count = final_summary.select(
    "neighborhood"
).distinct().count()


# ------------------------------------------------------------
# 9. COLLECT OVERALL CLASSIFICATION COUNTS
# ------------------------------------------------------------

classification_totals = df.groupBy(
    "crime_class"
).count().collect()

# Convert classification totals into a Python dictionary.

class_counts = {
    row["crime_class"]: row["count"]
    for row in classification_totals
}

persons_count = class_counts.get("Crimes Against Persons", 0)
property_count = class_counts.get("Crimes Against Property", 0)
other_count = class_counts.get("Other", 0)


# ------------------------------------------------------------
# 10. GET THE DATASET DATE RANGE
# ------------------------------------------------------------

date_range = df.agg(
    F.min("offense_date").alias("min_date"),
    F.max("offense_date").alias("max_date")
).collect()[0]

min_date = str(date_range["min_date"])
max_date = str(date_range["max_date"])


# ------------------------------------------------------------
# 11. CREATE THE FINAL TASK 1 SUMMARY REPORT
# ------------------------------------------------------------

report = f"""
TASK 1: SEATTLE INCIDENT DATA PIPELINE SUMMARY

DATA SOURCE
Seattle Police Department incident reports
Source API: https://data.seattle.gov/resource/tazs-3rd5.json
Date range requested: January 1, 2022 - December 31, 2024

CLEANING RESULTS
Raw records downloaded: 253651
Cleaned records retained: {cleaned_count}
Total records removed during cleaning: {253651 - cleaned_count}
Distinct neighbourhoods: {neighborhood_count}
Cleaned date range: {min_date} to {max_date}

CLASSIFICATION MAPPING
PERSON   -> Crimes Against Persons
PROPERTY -> Crimes Against Property
Other source categories -> Other

CLASSIFICATION TOTALS
Crimes Against Persons: {persons_count}
Crimes Against Property: {property_count}
Other: {other_count}
Total classified incidents: {persons_count + property_count + other_count}

MONTHLY SUMMARY
Number of neighbourhood/year/month rows: {summary_rows}

Each summary row includes:
- Neighbourhood
- Year
- Month
- Total incidents
- Crimes against persons
- Crimes against property
- Other incidents
- Top three offence subcategories and counts

OUTPUT
processed/neighbourhood_month.parquet
"""

# Save the report as a text file.

with open("results/t1_summary.txt", "w", encoding="utf-8") as file:
    file.write(report.strip() + "\n")


# ------------------------------------------------------------
# 12. DISPLAY RESULTS FOR VERIFICATION
# ------------------------------------------------------------

print("\n--- CLASSIFICATION TOTALS ---")
print(f"Crimes Against Persons: {persons_count}")
print(f"Crimes Against Property: {property_count}")
print(f"Other: {other_count}")
print(f"Total classified incidents: {persons_count + property_count + other_count}")

print("\n--- MONTHLY SUMMARY SAMPLE ---")

final_summary.show(10, truncate=False)

print("\n--- TASK 1 OUTPUTS ---")
print("processed/neighbourhood_month.parquet")
print("results/t1_summary.txt")

print("\nTask 1 classification and aggregation completed successfully!")

# Stop Spark.

spark.stop()
