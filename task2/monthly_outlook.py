

""""
# TASK 2: MONTHLY NEIGHBOURHOOD OUTLOOK

# This script analyzes Seattle incident data for a month selected
# by the user. It calculates:
#
#   1. The average incidents for each neighbourhood in that month
#      across 2022, 2023, and 2024.
#   2. Each neighbourhood's share of the city's incident total.
#   3. The seasonal ratio for each neighbourhood.
#   4. Three ranking lists:
#          - 5 neighbourhoods with the most incidents
#          - 5 neighbourhoods with the largest seasonal increase
#          - 5 neighbourhoods with the fewest incidents
#   5. A grounded traveler-friendly summary using Groq.
#
# The script saves:
#   - results/t2_outlook_<month>.csv
#   - results/t2_summary_<month>.md
#
# The CSV contains the full neighbourhood outlook.
# The LLM receives the 15 ranking rows.
#
# The LLM summary is checked against the numerical data it received.
# If the summary fails the check, the script retries once.
# If it still fails, the Markdown file contains the tables instead.
"""


# ------------------------------------------------------------
# 1. IMPORT LIBRARIES
# ------------------------------------------------------------

# argparse allows the user to choose a month when running the script.
import argparse

# os handles folders and file paths.
import os

# re is used to extract numerical values from the LLM summary.
import re

# time allows a short delay between retries.
import time

# requests sends the API request to Groq.
import requests

# pandas handles the calculations and ranking tables.
import pandas as pd

# Spark reads the existing processed Task 1 dataset.
from pyspark.sql import SparkSession

# dotenv loads environment variables from the .env file.
from dotenv import load_dotenv


# ------------------------------------------------------------
# 2. CONFIGURATION
# ------------------------------------------------------------

# Load environment variables, including the Groq API key.
# The actual API key is stored in .env and is not hard-coded.
load_dotenv()

# This is the Parquet file produced by Task 1.
INPUT_FILE = "processed/neighbourhood_month.parquet"

# All Task 2 output files will be saved in this folder.
OUTPUT_FOLDER = "results"

# Task 2 analyzes these three years.
YEARS = [2022, 2023, 2024]

# Maps month numbers to their names.
# This is used for filenames and readable output.
MONTH_NAMES = {
    1: "January",
    2: "February",
    3: "March",
    4: "April",
    5: "May",
    6: "June",
    7: "July",
    8: "August",
    9: "September",
    10: "October",
    11: "November",
    12: "December"
}

# Groq API endpoint used to generate the explanation.
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

# The model specified for the project's main LLM.
GROQ_MODEL = "openai/gpt-oss-120b"


# ------------------------------------------------------------
# 3. NUMERICAL VALIDATION FUNCTIONS
# ------------------------------------------------------------

def extract_numbers(text):
    """
    Extract numerical tokens from text.

    This function searches text for numbers, including:
        - Whole numbers
        - Decimal numbers
        - Numbers with commas
        - Percentages
        - Negative numbers

    These extracted numbers will be used to check whether
    the LLM introduced unsupported numerical values.
    """

    return re.findall(
        r"(?<![A-Za-z])[-+]?\d[\d,]*(?:\.\d+)?%?",
        text
    )


def normalize_number(number):
    """
    Normalize a number before comparing it.

    For example:
        1,000   becomes 1000
        25%     becomes 25
        25.00   remains 25.00

    Removing commas and percent signs helps compare numbers
    that may be formatted differently.
    """

    return number.replace(",", "").replace("%", "").strip()


def validate_summary(summary, rows_sent):
    """
    Check whether all numerical tokens in the LLM summary
    are present in the numerical data sent to the LLM.

    The source data is converted into CSV text so the check
    uses the same numerical information that was supplied
    to the LLM.

    Returns:
        valid: True if all numbers are supported.
        unsupported: A set of unsupported numerical tokens.
    """

    # Convert the 15 ranking rows to CSV text.
    source_text = rows_sent.to_csv(index=False)

    # Extract all numerical tokens from the source CSV.
    source_numbers = {
        normalize_number(number)
        for number in extract_numbers(source_text)
    }

    # Extract all numerical tokens from the LLM response.
    summary_numbers = {
        normalize_number(number)
        for number in extract_numbers(summary)
    }

    # Any summary number not present in the source data
    # is considered unsupported by this basic validator.
    unsupported = summary_numbers - source_numbers

    # The summary passes only if no unsupported numbers exist.
    valid = len(unsupported) == 0

    return valid, unsupported


# ------------------------------------------------------------
# 4. GROQ SUMMARY GENERATION
# ------------------------------------------------------------

def generate_grounded_summary(rows_sent, month_name):
    """
    Send the 15 ranking rows to Groq and request a short
    traveler-friendly explanation.

    The data is supplied as CSV text in the user message.

    The system message instructs the LLM to use only the
    numerical information provided.

    The response is checked against the CSV data.

    The script tries twice:
        1. Original request
        2. Retry with stricter instructions if validation fails

    If both attempts fail, None is returned so that the
    program can save tables instead of an unverified summary.
    """

    # Retrieve the Groq API key from the .env file.
    api_key = os.getenv("GROQ_API_KEY")

    # If the key is missing, do not attempt the API request.
    if not api_key:

        print("\nGROQ_API_KEY was not found in the .env file.")

        return None

    # Convert the 15 ranking rows into CSV text.
    # This CSV will be included directly in the user message.
    csv_text = rows_sent.to_csv(index=False)

    # The system message defines how the LLM should respond.
    # It emphasizes numerical grounding and responsible language.
    system_prompt = (
        "You are a travel information assistant. "
        "Summarize reported incident statistics for a traveler. "
        "Use only the numerical values supplied in the user's CSV data. "
        "Do not invent, calculate, estimate, round, or derive new numbers. "
        "Any number used in your response must appear exactly as a numerical "
        "value in the supplied CSV. Do not introduce other numerical claims. "
        "Describe reported incidents responsibly. Do not label neighborhoods "
        "as dangerous or safe. "
        "Write a short, readable traveler-friendly summary. "
        "Discuss the highest incident counts, seasonal increases, and lowest "
        "incident counts using the supplied ranking rows. "
        "Avoid making claims about personal safety or risk."
    )

    # The user message contains the selected month and the actual CSV data.
    # The LLM is asked to interpret the rows without adding new numbers.
    user_prompt = (
        f"Here are the 15 ranking rows for Seattle for {month_name}. "
        "They contain the highest incident counts, largest seasonal increases, "
        "and fewest incident counts. The data includes incident averages, "
        "persons/property averages, city shares, and seasonal ratios. "
        "Use only the values exactly as they appear in this data. "
        "Do not introduce any other numbers. "
        "Write a short traveler-friendly summary.\n\n"
        "CSV DATA:\n"
        f"{csv_text}"
    )

    # Headers authenticate the request using the Groq API key.
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    # The payload contains the model, temperature, and messages.
    # Temperature 0 helps make the response more consistent.
    payload = {
        "model": GROQ_MODEL,
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]
    }

    # Try the request and validation up to two times.
    for attempt in range(2):

        try:

            # Send the API request to Groq.
            response = requests.post(
                GROQ_API_URL,
                headers=headers,
                json=payload,
                timeout=60
            )

            # Raise an exception if the API request fails.
            response.raise_for_status()

            # Convert the API response into JSON.
            result = response.json()

            # Extract the generated summary from the response.
            summary = result["choices"][0]["message"]["content"]

            # Check the summary against the CSV data.
            valid, unsupported = validate_summary(
                summary,
                rows_sent
            )

            # If the summary passes, return it.
            if valid:

                print(
                    f"\nLLM numerical validation passed "
                    f"(attempt {attempt + 1})."
                )

                return summary

            # Report that validation did not pass.
            print(
                f"\nLLM numerical validation failed "
                f"(attempt {attempt + 1})."
            )

            # Display unsupported values to help with debugging.
            if unsupported:

                print(
                    "Unsupported numerical values:",
                    sorted(unsupported)
                )

            # If the first response fails, add it to the conversation
            # and request a stricter rewrite.
            if attempt == 0:

                # Include the first assistant response in the conversation.
                payload["messages"].append({
                    "role": "assistant",
                    "content": summary
                })

                # Ask the model to rewrite the summary without
                # unsupported numerical values.
                payload["messages"].append({
                    "role": "user",
                    "content": (
                        "Your previous summary failed the numerical check. "
                        "Rewrite it using ONLY numerical tokens that appear "
                        "exactly in the CSV supplied earlier. Do not calculate "
                        "percentages, round values, or introduce any numbers "
                        "that are not explicitly in the CSV."
                    )
                })

                # Pause briefly before the next attempt.
                time.sleep(1)

        # Handle API errors, connection issues, and response problems.
        except Exception as e:

            print(f"\nGroq request failed: {e}")

            # Retry once after a short delay.
            if attempt == 0:

                time.sleep(1)

    # If both attempts fail, return None.
    # The caller will save the tables instead.
    print(
        "\nLLM summary did not pass numerical validation. "
        "The program will use the tables instead."
    )

    return None


# ------------------------------------------------------------
# 5. CALCULATE THE MONTHLY OUTLOOK
# ------------------------------------------------------------

def calculate_outlook(month, data):
    """
    Calculate the monthly outlook for the selected month.

    The calculations use the processed Spark dataset from Task 1.

    This function:
        - Converts the dataset to Pandas.
        - Keeps the three project years.
        - Completes missing neighbourhood/year/month combinations.
        - Calculates monthly averages.
        - Calculates city shares.
        - Calculates seasonal ratios.
        - Creates three ranking lists.
        - Saves the CSV and Markdown files.
        - Sends the 15 ranking rows to Groq.
    """

    # Convert the Spark DataFrame to Pandas.
    # Task 1 already aggregated the data by neighbourhood/year/month,
    # so this dataset is small enough for these calculations.
    df = data.toPandas()

    # Keep only 2022, 2023, and 2024.
    df = df[df["year"].isin(YEARS)].copy()

    # These columns represent the incident counts used in Task 2.
    count_columns = [
        "total_incidents",
        "crimes_against_persons",
        "crimes_against_property",
        "other_incidents"
    ]

    # Convert each count column to numeric values.
    # Invalid values become zero.
    for col in count_columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        ).fillna(0)

    # Get the neighbourhood names present in the dataset.
    neighborhoods = sorted(
        df["neighborhood"].dropna().unique()
    )

    # --------------------------------------------------------
    # COMPLETE THE MONTHLY DATA
    # --------------------------------------------------------

    # Create a complete index containing every neighbourhood,
    # each of the three years, and every month from 1 to 12.
    #
    # This ensures that if a neighbourhood has no incidents
    # in a month, that month is represented by zero rather
    # than being excluded from the seasonal calculations.
    complete_index = pd.MultiIndex.from_product(
        [neighborhoods, YEARS, range(1, 13)],
        names=["neighborhood", "year", "month"]
    )

    # Aggregate any duplicate neighbourhood/year/month rows.
    # This ensures there is only one row for each combination.
    df = (
        df.groupby(
            ["neighborhood", "year", "month"]
        )[count_columns]
        .sum()
    )

    # Add missing combinations and fill them with zero.
    # Then convert the index back into regular columns.
    df = df.reindex(
        complete_index,
        fill_value=0
    ).reset_index()

    # --------------------------------------------------------
    # CALCULATE THE SELECTED MONTH'S AVERAGES
    # --------------------------------------------------------

    # Filter the completed dataset to the month selected by the user.
    selected = df[df["month"] == month].copy()

    # Calculate the average count across the three years
    # for every neighbourhood.
    outlook = (
        selected.groupby("neighborhood")[count_columns]
        .mean()
        .reset_index()
    )

    # Rename the columns so the output is easier to interpret.
    outlook = outlook.rename(columns={
        "total_incidents": "selected_month_average",
        "crimes_against_persons": "persons_average",
        "crimes_against_property": "property_average",
        "other_incidents": "other_average"
    })

    # --------------------------------------------------------
    # CALCULATE EACH NEIGHBOURHOOD'S CITY SHARE
    # --------------------------------------------------------

    # Sum the selected-month averages across all neighbourhoods.
    # This represents the city's average total for that month
    # across the three years.
    city_average = outlook["selected_month_average"].sum()

    # Calculate the percentage of the city total contributed
    # by each neighbourhood.
    if city_average > 0:

        outlook["city_share_percent"] = (
            outlook["selected_month_average"]
            / city_average * 100
        )

    else:

        # Avoid division by zero if the city total is zero.
        outlook["city_share_percent"] = 0

    # --------------------------------------------------------
    # CALCULATE THE SEASONAL RATIO
    # --------------------------------------------------------

    # Calculate each neighbourhood's average monthly incident
    # count across all 36 months (3 years x 12 months).
    overall_average = (
        df.groupby("neighborhood")["total_incidents"]
        .mean()
        .reset_index()
    )

    # Rename this column for clarity.
    overall_average = overall_average.rename(columns={
        "total_incidents": "overall_monthly_average"
    })

    # Add the overall monthly average to the selected-month
    # outlook table using the neighbourhood name.
    outlook = outlook.merge(
        overall_average,
        on="neighborhood",
        how="left"
    )

    # Calculate the seasonal ratio for each neighbourhood.
    #
    # Ratio = selected month's average incidents /
    #         overall monthly average incidents
    #
    # A ratio above 1 means the selected month is above
    # the neighbourhood's average monthly incident level.
    # A ratio below 1 means it is below that average.
    outlook["seasonal_ratio"] = outlook.apply(
        lambda row: (
            row["selected_month_average"]
            / row["overall_monthly_average"]
            if row["overall_monthly_average"] > 0
            else 0
        ),
        axis=1
    )

    # --------------------------------------------------------
    # 6. CREATE THE THREE RANKING LISTS
    # --------------------------------------------------------

    # Rank neighbourhoods from highest to lowest selected-month
    # incident average. Keep the first five.
    most_incidents = (
        outlook.sort_values(
            "selected_month_average",
            ascending=False
        ).head(5).copy()
    )

    # Add a label to identify this ranking category.
    most_incidents["list_type"] = "Most incidents"

    # Rank neighbourhoods from highest to lowest seasonal ratio.
    # Keep the first five.
    seasonal_increases = (
        outlook.sort_values(
            "seasonal_ratio",
            ascending=False
        ).head(5).copy()
    )

    # Add a label to identify this ranking category.
    seasonal_increases["list_type"] = "Largest seasonal increase"

    # Rank neighbourhoods from lowest to highest incident average.
    # Keep the first five.
    fewest_incidents = (
        outlook.sort_values(
            "selected_month_average",
            ascending=True
        ).head(5).copy()
    )

    # Add a label to identify this ranking category.
    fewest_incidents["list_type"] = "Fewest incidents"

    # --------------------------------------------------------
    # COMBINE THE 15 RANKING ROWS
    # --------------------------------------------------------

    # Combine the three lists into one DataFrame.
    # Each list contains five rows, resulting in 15 rows.
    #
    # A neighbourhood may appear in more than one list.
    # This is intentional because each list ranks a different
    # characteristic of the neighbourhood.
    rankings = pd.concat(
        [
            most_incidents,
            seasonal_increases,
            fewest_incidents
        ],
        ignore_index=True
    )

    # Add the selected month number to each ranking row.
    rankings["month"] = month

    # Add the selected month name to each ranking row.
    rankings["month_name"] = MONTH_NAMES[month]

    # Include the years being analyzed in the ranking data.
    rankings["years"] = "2022, 2023, 2024"

    # --------------------------------------------------------
    # 7. SAVE THE FULL OUTLOOK CSV
    # --------------------------------------------------------

    # Make sure the results directory exists.
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    # Create a copy of the full neighbourhood outlook.
    # This CSV contains every neighbourhood, not just the 15
    # rows selected for the LLM.
    full_outlook = outlook.copy()

    # Add a column to identify which ranking lists
    # each neighbourhood belongs to.
    full_outlook["ranking_lists"] = ""

    # Build a dictionary mapping each neighbourhood
    # to its ranking categories.
    ranking_map = {}

    # Iterate through the three ranking lists.
    for list_name, ranking_df in [
        ("Most incidents", most_incidents),
        ("Largest seasonal increase", seasonal_increases),
        ("Fewest incidents", fewest_incidents)
    ]:

        # Add the ranking category for each neighbourhood.
        for neighborhood in ranking_df["neighborhood"]:

            # Some neighbourhoods may appear in multiple lists.
            # This dictionary stores all applicable categories.
            ranking_map.setdefault(
                neighborhood,
                []
            ).append(list_name)

    # Assign the categories to the full outlook table.
    # Neighbourhoods not ranked in any list receive an empty string.
    full_outlook["ranking_lists"] = (
        full_outlook["neighborhood"].map(
            lambda neighborhood: "; ".join(
                ranking_map.get(neighborhood, [])
            )
        )
    )

    # Add the selected month number and name to the full CSV.
    full_outlook["month"] = month
    full_outlook["month_name"] = MONTH_NAMES[month]

    # Create the CSV filename using the selected month.
    csv_file = os.path.join(
        OUTPUT_FOLDER,
        f"t2_outlook_{MONTH_NAMES[month].lower()}.csv"
    )

    # Save all neighbourhoods and their calculated metrics.
    full_outlook.to_csv(
        csv_file,
        index=False
    )

    # --------------------------------------------------------
    # 8. SEND THE 15 RANKING ROWS TO GROQ
    # --------------------------------------------------------

    # Send the combined ranking rows to the LLM.
    # The data is converted into CSV text inside the
    # generate_grounded_summary() function.
    #
    # The returned value will be:
    #   - A validated summary, if the LLM succeeds.
    #   - None, if the request fails or validation fails.
    summary = generate_grounded_summary(
        rankings,
        MONTH_NAMES[month]
    )

    # --------------------------------------------------------
    # 9. SAVE THE MARKDOWN SUMMARY
    # --------------------------------------------------------

    # Create the Markdown filename for the selected month.
    summary_file = os.path.join(
        OUTPUT_FOLDER,
        f"t2_summary_{MONTH_NAMES[month].lower()}.md"
    )

    # Open the Markdown file for writing.
    with open(
        summary_file,
        "w",
        encoding="utf-8"
    ) as f:

        # Write the document title.
        f.write(
            f"# {MONTH_NAMES[month]} Neighbourhood Outlook\n\n"
        )

        # Explain the averages and seasonal ratio.
        f.write(
            "Incident averages are calculated across 2022, 2023, "
            "and 2024. Seasonal ratios compare the selected-month "
            "average against the neighbourhood's average across "
            "all 36 months.\n\n"
        )

        # ----------------------------------------------------
        # WRITE THE LLM SUMMARY OR FALLBACK
        # ----------------------------------------------------

        # If the LLM summary passes validation, include it.
        if summary is not None:

            f.write("## Traveler-Friendly Summary\n\n")

            f.write(summary.strip() + "\n\n")

        else:

            # If validation failed or the API request failed,
            # do not include an unverified LLM summary.
            # Instead, explain that the tables are provided.
            f.write(
                "## Traveler-Friendly Summary\n\n"
                "The LLM summary could not pass numerical validation "
                "or the request failed. The following rankings are "
                "provided directly from the calculated data instead.\n\n"
            )

        # ----------------------------------------------------
        # HELPER FUNCTION FOR WRITING MARKDOWN TABLES
        # ----------------------------------------------------

        def write_table(title, table):
            """
            Write a ranking table into the Markdown file.

            Each table includes:
                - Neighbourhood
                - Average incidents
                - City share
                - Seasonal ratio
                - Persons average
                - Property average
            """

            # Write the table heading.
            f.write(f"## {title}\n\n")

            # Select the columns that will appear in the table.
            display_table = table[
                [
                    "neighborhood",
                    "selected_month_average",
                    "city_share_percent",
                    "seasonal_ratio",
                    "persons_average",
                    "property_average"
                ]
            ].copy()

            # Rename the columns for readability.
            display_table.columns = [
                "Neighborhood",
                "Average incidents",
                "City share (%)",
                "Seasonal ratio",
                "Persons average",
                "Property average"
            ]

            # Convert the table into Markdown text.
            # Values are rounded to two decimal places
            # for presentation in the tables.
            f.write(
                display_table.to_markdown(
                    index=False,
                    floatfmt=".2f"
                )
            )

            # Add spacing after the table.
            f.write("\n\n")

        # ----------------------------------------------------
        # WRITE THE THREE RANKING TABLES
        # ----------------------------------------------------

        # Write the top five neighbourhoods by incident count.
        write_table(
            "Top 5 Most Incidents",
            most_incidents
        )

        # Write the top five neighbourhoods by seasonal ratio.
        write_table(
            "Top 5 Largest Seasonal Increases",
            seasonal_increases
        )

        # Write the five neighbourhoods with the fewest incidents.
        write_table(
            "Top 5 Fewest Incidents",
            fewest_incidents
        )

    # --------------------------------------------------------
    # 10. DISPLAY THE RESULTS IN THE TERMINAL
    # --------------------------------------------------------

    # Print the selected month.
    print(f"\nMonth: {MONTH_NAMES[month]}")

    # Print the locations of the generated files.
    print(f"CSV saved: {csv_file}")
    print(f"Summary saved: {summary_file}")

    # --------------------------------------------------------
    # DISPLAY THE TOP FIVE MOST INCIDENTS
    # --------------------------------------------------------

    print("\n--- MOST INCIDENTS ---")

    # Display the average incident count, city share,
    # persons average, and property average.
    print(
        most_incidents[
            [
                "neighborhood",
                "selected_month_average",
                "city_share_percent",
                "persons_average",
                "property_average"
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------
    # DISPLAY THE TOP FIVE SEASONAL INCREASES
    # --------------------------------------------------------

    print("\n--- LARGEST SEASONAL INCREASES ---")

    # Display the seasonal ratio and incident averages.
    print(
        seasonal_increases[
            [
                "neighborhood",
                "seasonal_ratio",
                "selected_month_average",
                "persons_average",
                "property_average"
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------
    # DISPLAY THE FIVE FEWEST INCIDENTS
    # --------------------------------------------------------

    print("\n--- FEWEST INCIDENTS ---")

    # Display the average incident count, city share,
    # persons average, and property average.
    print(
        fewest_incidents[
            [
                "neighborhood",
                "selected_month_average",
                "city_share_percent",
                "persons_average",
                "property_average"
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------
    # DISPLAY THE LLM SUMMARY OR FALLBACK
    # --------------------------------------------------------

    # If a validated summary exists, display it.
    if summary is not None:

        print("\n--- GROQ SUMMARY ---")
        print(summary)

    else:

        # If validation failed, report that tables were saved.
        print("\n--- SUMMARY FALLBACK ---")
        print(
            "Tables saved instead of an unverified LLM summary."
        )

    # Return the 15 ranking rows for possible further use.
    return rankings


# ------------------------------------------------------------
# 11. MAIN PROGRAM
# ------------------------------------------------------------

# This section executes when the script is run directly
# from the terminal.
if __name__ == "__main__":

    # Create the command-line argument parser.
    parser = argparse.ArgumentParser(
        description="Generate Seattle's monthly neighbourhood outlook."
    )

    # Require the user to specify a month from 1 to 12.
    # For example, --month 7 analyzes July.
    parser.add_argument(
        "--month",
        type=int,
        required=True,
        choices=range(1, 13),
        help="Month number (1-12)"
    )

    # Read the command-line arguments.
    args = parser.parse_args()

    # Create a local Spark session.
    # Spark is used to read the Task 1 Parquet dataset.
    spark = (
        SparkSession.builder
        .appName("SeattleMonthlyOutlook")
        .master("local[*]")
        .getOrCreate()
    )

    # Reduce Spark log messages so the terminal output
    # focuses on the Task 2 results.
    spark.sparkContext.setLogLevel("ERROR")

    # Use try/finally to ensure Spark is stopped
    # even if an error occurs during the calculations.
    try:

        # Read the processed neighbourhood/month dataset
        # created during Task 1.
        data = spark.read.parquet(INPUT_FILE)

        # Calculate the outlook for the chosen month.
        calculate_outlook(
            args.month,
            data
        )

    finally:

        # Stop Spark when the program is finished.
        spark.stop()