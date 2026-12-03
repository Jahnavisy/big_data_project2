
"""
# TASK 3: LLM CRIME ESTIMATE COMPARISON
# CS4371 Group Project 2 - SafeStay
#
# This script:
# 1. Loads the Task 1 neighbourhood-month incident data.
# 2. Calculates each neighbourhood's real average monthly incidents.
# 3. Asks Groq and Gemini to estimate crime levels WITHOUT data.
# 4. Asks both models to estimate crime levels WITH data.
# 5. Validates each model's JSON response.
# 6. Calculates Spearman correlation, top-5 overlap, and median
#    percentage error for each experiment.
# 7. Identifies skipped and invented neighbourhoods.
# 8. Saves the answers, comparison CSV, and metrics text file.
#
# Usage:
#     python task3/compare_llm_crime.py
"""

import os
import json
import time
import re
import requests
import pandas as pd

from dotenv import load_dotenv
from scipy.stats import spearmanr
from pyspark.sql import SparkSession


# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

GROQ_MODEL = "openai/gpt-oss-120b"
GEMINI_MODEL = "gemini-3.8-flash"

INPUT_FILE = "processed/neighbourhood_month.parquet"

ANSWERS_FILE = "results/t3_llm_answers.json"
COMPARISON_FILE = "results/t3_comparison.csv"
METRICS_FILE = "results/t3_metrics.txt"

YEARS = [2022, 2023, 2024]
MONTHS = list(range(1, 13))

# The actual monthly average is calculated over all 36 calendar months.
# Missing neighbourhood-month records are treated as zero incidents.


# ------------------------------------------------------------
# 2. LOAD AND CALCULATE THE REAL DATA
# ------------------------------------------------------------

def calculate_actual_averages():

    """
    Load the Task 1 Parquet data and calculate the real monthly
    incident average for every neighbourhood over 36 months.

    Missing months are filled with zero so that every neighbourhood
    is evaluated over the same 36-month period.
    """

    spark = (
        SparkSession.builder
        .master("local[*]")
        .appName("SafeStayTask3")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    data = spark.read.parquet(INPUT_FILE)

    # Convert the small aggregated dataset into Pandas for calculations.
    df = data.select(
        "neighborhood",
        "year",
        "month",
        "total_incidents"
    ).toPandas()

    spark.stop()

    neighborhoods = sorted(df["neighborhood"].dropna().unique().tolist())

    # Sum incident records in case any duplicate aggregation rows exist.
    monthly_data = (
        df.groupby(["neighborhood", "year", "month"])["total_incidents"]
        .sum()
        .reset_index()
    )

    actual_averages = {}

    # Calculate a monthly average over all 36 months for every area.
    for neighborhood in neighborhoods:

        monthly_counts = []

        for year in YEARS:
            for month in MONTHS:

                matching_rows = monthly_data[
                    (monthly_data["neighborhood"] == neighborhood)
                    & (monthly_data["year"] == year)
                    & (monthly_data["month"] == month)
                ]

                if matching_rows.empty:
                    count = 0
                else:
                    count = int(matching_rows["total_incidents"].sum())

                monthly_counts.append(count)

        actual_averages[neighborhood] = sum(monthly_counts) / 36

    print("Loaded", len(neighborhoods), "neighbourhoods.")
    print("Calculated actual monthly averages over 36 months.")

    return neighborhoods, actual_averages


# ------------------------------------------------------------
# 3. BUILD THE PROMPTS
# ------------------------------------------------------------

def build_prompt(neighborhoods, actual_averages, include_data):

    """
    Build the prompt for the LLM.

    The WITHOUT DATA experiment includes only the neighbourhood names.

    The WITH DATA experiment also includes the real average monthly
    incident counts calculated from the Task 1 dataset.
    """

    neighborhood_list = "\n".join(neighborhoods)

    if include_data:

        data_rows = [
            "neighborhood,actual_average_monthly_incidents"
        ]

        for neighborhood in neighborhoods:

            average = actual_averages[neighborhood]

            data_rows.append(
                f'"{neighborhood}",{average:.4f}'
            )

        data_csv = "\n".join(data_rows)

        data_section = (
            "\n\nHere is the actual neighbourhood incident data "
            "from the city dataset, formatted as CSV:\n\n"
            + data_csv
            + "\n\nUse the supplied data to determine your ratings "
            "and estimated monthly incidents."
        )

    else:

        data_section = (
            "\n\nYou do not have access to actual incident data. "
            "Make your best estimates based on your existing knowledge."
        )

    prompt = f"""
You are estimating reported crime incident levels across
neighbourhoods in Seattle, Washington.

For every neighbourhood listed below, provide:

1. A crime-level rating from 1 to 5:
   1 = fewest reported incidents
   5 = most reported incidents

2. Your estimated total number of reported incidents per month.

Use the same general definition of reported incidents for
every neighbourhood. Do not omit any neighbourhood.

Neighbourhoods:

{neighborhood_list}

{data_section}

Return ONLY valid JSON using exactly this structure:

{{
  "predictions": [
    {{
      "neighborhood": "NEIGHBORHOOD NAME",
      "rating": 1,
      "estimated_monthly_incidents": 100
    }}
  ]
}}

Rules:
- Include every neighbourhood exactly once.
- Use the exact neighbourhood names supplied.
- Rating must be an integer from 1 to 5.
- estimated_monthly_incidents must be a nonnegative number.
- Do not include explanations outside the JSON.
"""

    return prompt


# ------------------------------------------------------------
# 4. CALL THE GROQ MODEL
# ------------------------------------------------------------

def call_groq(prompt):

    """
    Send the prompt to Groq using its Chat Completions API.

    JSON mode is enabled to encourage a structured response.
    """

    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing from .env.")

    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0,
        "response_format": {
            "type": "json_object"
        }
    }

    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    result = response.json()

    return result["choices"][0]["message"]["content"]


# ------------------------------------------------------------
# 5. CALL THE GEMINI MODEL
# ------------------------------------------------------------

def call_gemini(prompt):

    """
    Send the prompt to Gemini using the Google GenAI SDK.
    """

    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is missing from .env.")

    from google import genai

    client = genai.Client(api_key=GEMINI_API_KEY)

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config={
            "temperature": 0
        }
    )

    return response.text


# ------------------------------------------------------------
# 6. VALIDATE AND PARSE JSON
# ------------------------------------------------------------

def parse_json_response(raw_response):

    """
    Parse the model response as JSON.

    If the model adds Markdown code fences, remove them.
    """

    text_response = raw_response.strip()

    # Remove optional Markdown JSON fences.
    text_response = re.sub(
        r"^```(?:json)?\s*",
        "",
        text_response,
        flags=re.IGNORECASE
    )

    text_response = re.sub(
        r"\s*```$",
        "",
        text_response
    )

    parsed = json.loads(text_response)

    if not isinstance(parsed, dict):
        raise ValueError("JSON response must be an object.")

    if "predictions" not in parsed:
        raise ValueError("JSON response is missing predictions.")

    if not isinstance(parsed["predictions"], list):
        raise ValueError("Predictions must be a JSON list.")

    return parsed


def validate_predictions(parsed, neighborhoods):

    """
    Check the predictions for missing, invented, duplicated,
    or invalid neighbourhood entries.

    This function does not silently replace model predictions.
    It records validation issues for the final output.
    """

    predictions = parsed["predictions"]

    expected_set = set(neighborhoods)

    returned_names = []
    valid_predictions = []

    issues = []

    for prediction in predictions:

        if not isinstance(prediction, dict):

            issues.append("Entry is not a JSON object.")
            continue

        name = prediction.get("neighborhood")

        if not isinstance(name, str):

            issues.append("Entry has no valid neighborhood name.")
            continue

        returned_names.append(name)

        if name not in expected_set:

            issues.append(
                f"Invented or incorrect neighborhood name: {name}"
            )

            continue

        rating = prediction.get("rating")

        estimate = prediction.get("estimated_monthly_incidents")

        if (
            isinstance(rating, bool)
            or not isinstance(rating, int)
            or rating < 1
            or rating > 5
        ):

            issues.append(
                f"Invalid rating for {name}: {rating}"
            )

            continue

        if (
            isinstance(estimate, bool)
            or not isinstance(estimate, (int, float))
            or not pd.notna(estimate)
            or estimate < 0
        ):

            issues.append(
                f"Invalid incident estimate for {name}: {estimate}"
            )

            continue

        valid_predictions.append({
            "neighborhood": name,
            "rating": rating,
            "estimated_monthly_incidents": float(estimate)
        })

    # Identify neighbourhoods that the model did not return.
    returned_set = set(returned_names)

    skipped = sorted(expected_set - returned_set)

    # Identify duplicate neighbourhood names.
    duplicates = sorted(
        name for name in set(returned_names)
        if returned_names.count(name) > 1
    )

    if skipped:

        issues.append(
            "Skipped neighbourhoods: " + ", ".join(skipped)
        )

    if duplicates:

        issues.append(
            "Duplicate neighbourhoods: " + ", ".join(duplicates)
        )

    return {
        "valid_predictions": valid_predictions,
        "skipped_neighborhoods": skipped,
        "invented_neighborhoods": sorted(
            set(returned_names) - expected_set
        ),
        "duplicate_neighborhoods": duplicates,
        "validation_issues": issues,
        "valid_entry_count": len(valid_predictions)
    }


# ------------------------------------------------------------
# 7. CALCULATE COMPARISON METRICS
# ------------------------------------------------------------

def calculate_metrics(
    predictions,
    actual_averages,
    actual_top5,
    skipped,
    invented
):

    """
    Calculate the comparison metrics.

    Spearman correlation:
        Compares LLM ratings against real monthly averages.

    Top-5 overlap:
        Counts how many neighbourhoods appear in both the real
        top 5 and the model's top 5.

    Median percentage error:
        Median of absolute percentage errors for incident estimates.
        Actual averages of zero are excluded from percentage error
        calculations because division by zero is undefined.
    """

    matched = [
        prediction for prediction in predictions
        if prediction["neighborhood"] in actual_averages
    ]

    if len(matched) >= 2:

        ratings = [
            prediction["rating"]
            for prediction in matched
        ]

        actuals = [
            actual_averages[prediction["neighborhood"]]
            for prediction in matched
        ]

        correlation = float(
            spearmanr(ratings, actuals).statistic
        )

        if pd.isna(correlation):
            correlation = None

    else:

        correlation = None

    # Rank the model's neighbourhoods by rating, then by its
    # incident estimate to break ties.
    model_ranked = sorted(
        predictions,
        key=lambda prediction: (
            -prediction["rating"],
            -prediction["estimated_monthly_incidents"],
            prediction["neighborhood"]
        )
    )

    model_top5 = [
        prediction["neighborhood"]
        for prediction in model_ranked[:5]
    ]

    overlap = len(set(model_top5) & set(actual_top5))

    # Calculate absolute percentage errors for nonzero actual values.
    percentage_errors = []

    for prediction in matched:

        name = prediction["neighborhood"]

        actual = actual_averages[name]

        estimate = prediction["estimated_monthly_incidents"]

        if actual > 0:

            error = abs(estimate - actual) / actual * 100

            percentage_errors.append(error)

    if percentage_errors:

        median_percentage_error = float(
            pd.Series(percentage_errors).median()
        )

    else:

        median_percentage_error = None

    return {
        "spearman_correlation": correlation,
        "actual_top5": actual_top5,
        "model_top5": model_top5,
        "top5_overlap_count": overlap,
        "median_percentage_error": median_percentage_error,
        "percentage_error_count": len(percentage_errors),
        "matched_neighborhood_count": len(matched),
        "skipped_neighborhoods": skipped,
        "invented_neighborhoods": invented
    }


# ------------------------------------------------------------
# 8. MAIN EXECUTION
# ------------------------------------------------------------

def main():

    """
    Run all four experiments and save the required Task 3 outputs.
    """

    if not GROQ_API_KEY or not GEMINI_API_KEY:

        raise RuntimeError(
            "Both GROQ_API_KEY and GEMINI_API_KEY must be configured."
        )

    os.makedirs("results", exist_ok=True)

    neighborhoods, actual_averages = calculate_actual_averages()

    # The actual top five are determined by the real average
    # monthly incident count across the 36-month period.
    actual_ranked = sorted(
        actual_averages.items(),
        key=lambda item: (-item[1], item[0])
    )

    actual_top5 = [
        neighborhood
        for neighborhood, average in actual_ranked[:5]
    ]

    print("\nActual top 5 neighbourhoods:")
    for name in actual_top5:
        print(f"  {name}: {actual_averages[name]:.2f} incidents/month")

    # Save the real figures used as the comparison ground truth.
    ground_truth = {
        neighborhood: round(average, 6)
        for neighborhood, average in actual_averages.items()
    }

    all_answers = {
        "metadata": {
            "years": YEARS,
            "months_per_year": 12,
            "total_months": 36,
            "neighborhood_count": len(neighborhoods),
            "actual_average_definition": (
                "Average monthly incidents across 36 months, "
                "2022-2024, with missing neighbourhood-month "
                "records treated as zero."
            ),
            "actual_top5": actual_top5,
            "groq_model": GROQ_MODEL,
            "gemini_model": GEMINI_MODEL
        },
        "ground_truth": ground_truth,
        "experiments": {}
    }

    comparison_rows = []

    experiments = [
        ("Groq", "without_data", call_groq),
        ("Gemini", "without_data", call_gemini),
        ("Groq", "with_data", call_groq),
        ("Gemini", "with_data", call_gemini)
    ]

    for model_name, condition, model_function in experiments:

        print("\n" + "=" * 60)
        print(f"Running {model_name}: {condition}")
        print("=" * 60)

        include_data = condition == "with_data"

        prompt = build_prompt(
            neighborhoods,
            actual_averages,
            include_data
        )

        raw_response = None
        parsed_response = None
        validation = None

        # Retry the model call and parsing up to three times.
        for attempt in range(1, 4):

            try:

                print(f"Attempt {attempt}/3...")

                raw_response = model_function(prompt)

                parsed_response = parse_json_response(raw_response)

                validation = validate_predictions(
                    parsed_response,
                    neighborhoods
                )

                break

            except Exception as error:

                print(
                    f"Attempt {attempt} failed: {error}"
                )

                if attempt == 3:

                    raise RuntimeError(
                        f"{model_name} {condition} failed "
                        "after three attempts."
                    ) from error

                time.sleep(2)

        predictions = validation["valid_predictions"]

        metrics = calculate_metrics(
            predictions,
            actual_averages,
            actual_top5,
            validation["skipped_neighborhoods"],
            validation["invented_neighborhoods"]
        )

        experiment_key = f"{model_name}_{condition}"

        all_answers["experiments"][experiment_key] = {
            "model": model_name,
            "condition": condition,
            "prompt": prompt,
            "raw_response": raw_response,
            "parsed_response": parsed_response,
            "valid_predictions": predictions,
            "validation": validation,
            "metrics": metrics
        }

        comparison_rows.append({
            "model": model_name,
            "condition": condition,
            "spearman_correlation": metrics["spearman_correlation"],
            "top5_overlap_count": metrics["top5_overlap_count"],
            "median_percentage_error": metrics["median_percentage_error"],
            "percentage_error_count": metrics["percentage_error_count"],
            "matched_neighborhood_count": metrics["matched_neighborhood_count"],
            "skipped_neighborhoods": "; ".join(
                metrics["skipped_neighborhoods"]
            ),
            "invented_neighborhoods": "; ".join(
                metrics["invented_neighborhoods"]
            ),
            "duplicate_neighborhoods": "; ".join(
                validation["duplicate_neighborhoods"]
            ),
            "validation_issues": "; ".join(
                validation["validation_issues"]
            )
        })

        print("\nResults:")
        print("  Valid predictions:", validation["valid_entry_count"])
        print("  Spearman:", metrics["spearman_correlation"])
        print("  Top-5 overlap:", metrics["top5_overlap_count"], "/ 5")
        print("  Median percentage error:",
              metrics["median_percentage_error"])
        print("  Skipped:", validation["skipped_neighborhoods"])
        print("  Invented:", validation["invented_neighborhoods"])

        # Brief pause to avoid unnecessary rapid API calls.
        time.sleep(2)

    # --------------------------------------------------------
    # 9. SAVE THE JSON ANSWERS
    # --------------------------------------------------------

    with open(ANSWERS_FILE, "w", encoding="utf-8") as file:

        json.dump(
            all_answers,
            file,
            indent=2,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # 10. SAVE THE COMPARISON CSV
    # --------------------------------------------------------

    comparison_df = pd.DataFrame(comparison_rows)

    comparison_df.to_csv(
        COMPARISON_FILE,
        index=False
    )

    # --------------------------------------------------------
    # 11. SAVE THE METRICS SUMMARY
    # --------------------------------------------------------

    with open(METRICS_FILE, "w", encoding="utf-8") as file:

        file.write("TASK 3: LLM CRIME ESTIMATE COMPARISON\n")
        file.write("CS4371 Group Project 2 - SafeStay\n\n")

        file.write("Ground truth:\n")
        file.write(
            "Average monthly reported incidents across "
            "36 months (2022-2024).\n"
        )

        file.write(
            "Missing neighbourhood-month records were treated as zero.\n\n"
        )

        file.write("Actual top 5 neighbourhoods:\n")

        for name in actual_top5:

            file.write(
                f"- {name}: {actual_averages[name]:.2f}\n"
            )

        file.write("\n")

        for row in comparison_rows:

            file.write("=" * 60 + "\n")

            file.write(
                f"Model: {row['model']}\n"
            )

            file.write(
                f"Condition: {row['condition']}\n"
            )

            file.write(
                f"Spearman correlation: "
                f"{row['spearman_correlation']}\n"
            )

            file.write(
                f"Top-5 overlap: "
                f"{row['top5_overlap_count']} / 5\n"
            )

            file.write(
                f"Median percentage error: "
                f"{row['median_percentage_error']}\n"
            )

            file.write(
                f"Percentage error sample size: "
                f"{row['percentage_error_count']}\n"
            )

            file.write(
                f"Matched neighbourhoods: "
                f"{row['matched_neighborhood_count']}\n"
            )

            file.write(
                f"Skipped neighbourhoods: "
                f"{row['skipped_neighborhoods'] or 'None'}\n"
            )

            file.write(
                f"Invented neighbourhoods: "
                f"{row['invented_neighborhoods'] or 'None'}\n"
            )

            file.write(
                f"Duplicate neighbourhoods: "
                f"{row['duplicate_neighborhoods'] or 'None'}\n"
            )

            file.write(
                f"Validation issues: "
                f"{row['validation_issues'] or 'None'}\n\n"
            )

        file.write("=" * 60 + "\n")

        file.write(
            "Interpretation: Higher Spearman correlation indicates "
            "a stronger agreement between the model ratings and "
            "the real neighbourhood incident averages. Top-5 "
            "overlap counts how many real top-five areas the model "
            "identified. Median percentage error measures how far "
            "the incident estimates were from the actual monthly "
            "averages. These metrics evaluate reported incident "
            "counts, not the underlying safety of neighbourhoods.\n"
        )

    # --------------------------------------------------------
    # 12. FINAL STATUS
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("TASK 3 COMPLETED")
    print("=" * 60)

    print("Saved:")
    print(f"  {ANSWERS_FILE}")
    print(f"  {COMPARISON_FILE}")
    print(f"  {METRICS_FILE}")

    print("\nComparison table:")
    print(comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()