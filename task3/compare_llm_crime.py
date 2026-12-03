

"""
# TASK 3: LLM CRIME ESTIMATE COMPARISON
# CS4371 Group Project 2 - SafeStay
#
# This script:
# 1. Loads the Task 1 neighbourhood-month incident data.
# 2. Calculates each neighbourhood's real average monthly incidents.
# 3. Asks Groq and Ollama to estimate crime levels WITHOUT data.
# 4. Asks both models to estimate crime levels WITH data.
# 5. Validates each model's JSON response.
# 6. Calculates Spearman correlation, top-5 overlap, and median
#    percentage error for each experiment.
# 7. Identifies skipped and invented neighbourhoods.
# 8. Saves and checkpoints results after every experiment.
# 9. Allows completed experiments to be resumed without rerunning.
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

GROQ_MODEL = "openai/gpt-oss-120b"
OLLAMA_MODEL = "llama3.2:3b"
OLLAMA_URL = "http://localhost:11434/api/generate"

INPUT_FILE = "processed/neighbourhood_month.parquet"

ANSWERS_FILE = "results/t3_llm_answers.json"
COMPARISON_FILE = "results/t3_comparison.csv"
METRICS_FILE = "results/t3_metrics.txt"

YEARS = [2022, 2023, 2024]
MONTHS = list(range(1, 13))


# ------------------------------------------------------------
# 2. LOAD AND CALCULATE THE REAL DATA
# ------------------------------------------------------------

def calculate_actual_averages():

    """
    Load the Task 1 Parquet data and calculate the real monthly
    incident average for every neighbourhood over 36 months.
    """

    spark = (
        SparkSession.builder
        .master("local[*]")
        .appName("SafeStayTask3")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    data = spark.read.parquet(INPUT_FILE)

    df = data.select(
        "neighborhood",
        "year",
        "month",
        "total_incidents"
    ).toPandas()

    spark.stop()

    neighborhoods = sorted(
        df["neighborhood"].dropna().unique().tolist()
    )

    monthly_data = (
        df.groupby(["neighborhood", "year", "month"])
        ["total_incidents"]
        .sum()
        .reset_index()
    )

    actual_averages = {}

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
                    count = int(
                        matching_rows["total_incidents"].sum()
                    )

                monthly_counts.append(count)

        actual_averages[neighborhood] = (
            sum(monthly_counts) / 36
        )

    print("Loaded", len(neighborhoods), "neighbourhoods.")
    print("Calculated actual monthly averages over 36 months.")

    return neighborhoods, actual_averages


# ------------------------------------------------------------
# 3. BUILD THE PROMPTS
# ------------------------------------------------------------

def build_prompt(neighborhoods, actual_averages, include_data):

    """
    Build the LLM prompt.

    WITHOUT DATA: only neighbourhood names are supplied.

    WITH DATA: neighbourhood names and actual average incidents
    are supplied.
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

    If strict JSON mode fails, retry without JSON mode.
    """

    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing from .env.")

    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    # First attempt: use strict JSON mode.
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

    # If strict JSON mode fails, retry without it.
    if response.status_code == 400:

        print(
            "Groq JSON mode failed. "
            "Retrying without strict JSON mode..."
        )

        payload.pop("response_format")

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
# 5. CALL THE OLLAMA MODEL
# ------------------------------------------------------------

def call_ollama(prompt):

    """
    Send the prompt to the locally running Ollama model.
    """

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0,
            "num_ctx": 16384,
            "num_predict": 8192
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=600
    )

    response.raise_for_status()

    result = response.json()

    return result["response"]


# ------------------------------------------------------------
# 6. VALIDATE AND PARSE JSON
# ------------------------------------------------------------

def parse_json_response(raw_response):

    """
    Parse the model response as JSON.

    Remove Markdown code fences if present.
    """

    text_response = raw_response.strip()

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
    Check for missing, invented, duplicated, or invalid entries.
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

            issues.append(
                "Entry has no valid neighborhood name."
            )
            continue

        returned_names.append(name)

        if name not in expected_set:

            issues.append(
                f"Invented or incorrect neighborhood name: {name}"
            )

            continue

        rating = prediction.get("rating")

        estimate = prediction.get(
            "estimated_monthly_incidents"
        )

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

    returned_set = set(returned_names)

    skipped = sorted(expected_set - returned_set)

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
    Calculate Spearman correlation, top-5 overlap,
    and median percentage error.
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
# 8. SAVE CHECKPOINTS AND OUTPUTS
# ------------------------------------------------------------

def save_outputs(all_answers, actual_averages, actual_top5):

    """
    Save the JSON answers, comparison CSV, and metrics text file.

    This function runs after every completed experiment.
    """

    os.makedirs("results", exist_ok=True)

    # Save the full experiment results.
    with open(ANSWERS_FILE, "w") as file:

        json.dump(
            all_answers,
            file,
            indent=2
        )

    comparison_rows = []
    metrics_lines = []

    metrics_lines.append(
        "SAFE STAY - TASK 3 LLM COMPARISON"
    )

    metrics_lines.append(
        "Actual averages calculated across 2022-2024."
    )

    metrics_lines.append(
        "Actual top 5: " + ", ".join(actual_top5)
    )

    metrics_lines.append("")

    experiments = all_answers.get("experiments", {})

    for experiment_key, experiment in experiments.items():

        metrics = experiment.get("metrics", {})

        comparison_rows.append({

            "experiment": experiment_key,

            "model": experiment.get("model"),

            "condition": experiment.get("condition"),

            "spearman_correlation":
                metrics.get("spearman_correlation"),

            "top5_overlap_count":
                metrics.get("top5_overlap_count"),

            "median_percentage_error":
                metrics.get("median_percentage_error"),

            "percentage_error_count":
                metrics.get("percentage_error_count"),

            "matched_neighborhood_count":
                metrics.get("matched_neighborhood_count"),

            "skipped_neighborhoods":
                "; ".join(
                    metrics.get("skipped_neighborhoods", [])
                ),

            "invented_neighborhoods":
                "; ".join(
                    metrics.get("invented_neighborhoods", [])
                )
        })

        metrics_lines.append("=" * 60)

        metrics_lines.append(
            f"Experiment: {experiment_key}"
        )

        metrics_lines.append(
            f"Model: {experiment.get('model')}"
        )

        metrics_lines.append(
            f"Condition: {experiment.get('condition')}"
        )

        metrics_lines.append(
            f"Spearman correlation: "
            f"{metrics.get('spearman_correlation')}"
        )

        metrics_lines.append(
            f"Top-5 overlap: "
            f"{metrics.get('top5_overlap_count')}/5"
        )

        metrics_lines.append(
            f"Model top 5: "
            f"{metrics.get('model_top5')}"
        )

        metrics_lines.append(
            f"Median percentage error: "
            f"{metrics.get('median_percentage_error')}"
        )

        metrics_lines.append(
            f"Matched neighbourhoods: "
            f"{metrics.get('matched_neighborhood_count')}"
        )

        metrics_lines.append(
            f"Skipped neighbourhoods: "
            f"{metrics.get('skipped_neighborhoods')}"
        )

        metrics_lines.append(
            f"Invented neighbourhoods: "
            f"{metrics.get('invented_neighborhoods')}"
        )

        metrics_lines.append(
            f"Validation issues: "
            f"{experiment.get('validation', {}).get('validation_issues')}"
        )

        metrics_lines.append("")

    pd.DataFrame(comparison_rows).to_csv(
        COMPARISON_FILE,
        index=False
    )

    with open(METRICS_FILE, "w") as file:

        file.write("\n".join(metrics_lines))

    print("\nCheckpoint saved:")
    print(" -", ANSWERS_FILE)
    print(" -", COMPARISON_FILE)
    print(" -", METRICS_FILE)


# ------------------------------------------------------------
# 9. MAIN EXECUTION
# ------------------------------------------------------------

def main():

    """
    Run four experiments and checkpoint each completed experiment.

    Existing completed experiments are skipped when resuming.
    """

    if not GROQ_API_KEY:

        raise RuntimeError(
            "GROQ_API_KEY is missing from .env."
        )

    os.makedirs("results", exist_ok=True)

    neighborhoods, actual_averages = calculate_actual_averages()

    actual_ranked = sorted(
        actual_averages.items(),
        key=lambda item: (-item[1], item[0])
    )

    actual_top5 = [
        neighborhood
        for neighborhood, average in actual_ranked[:5]
    ]

    # Load existing checkpoints if they are compatible.
    if os.path.exists(ANSWERS_FILE):

        try:

            with open(ANSWERS_FILE, "r") as file:

                existing_answers = json.load(file)

            if (
                isinstance(existing_answers, dict)
                and isinstance(
                    existing_answers.get("experiments"),
                    dict
                )
            ):

                all_answers = existing_answers

                print(
                    "Loaded existing checkpoint:",
                    len(all_answers["experiments"]),
                    "completed experiment(s)."
                )

            else:

                all_answers = {
                    "metadata": {},
                    "experiments": {}
                }

        except (json.JSONDecodeError, OSError):

            all_answers = {
                "metadata": {},
                "experiments": {}
            }

    else:

        all_answers = {
            "metadata": {},
            "experiments": {}
        }

    # Update metadata.
    all_answers["metadata"] = {

        "actual_averages": actual_averages,

        "actual_top5": actual_top5,

        "neighborhood_count": len(neighborhoods),

        "years": YEARS,

        "months": MONTHS,

        "groq_model": GROQ_MODEL,

        "ollama_model": OLLAMA_MODEL
    }

    all_answers.setdefault("experiments", {})

    # Four experiments.
    experiments = [

        (
            "Groq_without_data",
            "Groq",
            "without_data",
            call_groq
        ),

        (
            "Ollama_without_data",
            "Ollama",
            "without_data",
            call_ollama
        ),

        (
            "Groq_with_data",
            "Groq",
            "with_data",
            call_groq
        ),

        (
            "Ollama_with_data",
            "Ollama",
            "with_data",
            call_ollama
        )
    ]

    for (
        experiment_key,
        model_name,
        condition,
        model_function
    ) in experiments:

        # Resume without repeating completed experiments.
        if experiment_key in all_answers["experiments"]:

            print(
                "\nSkipping completed experiment:",
                experiment_key
            )

            continue

        print("\n" + "=" * 60)

        print("Running:", experiment_key)

        print("=" * 60)

        include_data = condition == "with_data"

        # Groq with data is split into smaller batches because
        # its full 59-neighbourhood response was incomplete.
        if experiment_key == "Groq_with_data":

            combined_predictions = []
            batch_size = 15
            experiment_failed = False

            for start in range(0, len(neighborhoods), batch_size):

                batch_neighborhoods = neighborhoods[
                    start:start + batch_size
                ]

                batch_number = start // batch_size + 1

                print(
                    f"\nGroq data batch "
                    f"{batch_number}/"
                    f"{(len(neighborhoods) + batch_size - 1) // batch_size}"
                )

                batch_prompt = build_prompt(
                    batch_neighborhoods,
                    actual_averages,
                    True
                )

                batch_response = None

                for attempt in range(1, 4):

                    try:

                        print(
                            f"Attempt {attempt}/3 "
                            f"for batch {batch_number}"
                        )

                        batch_response = call_groq(batch_prompt)

                        batch_parsed = parse_json_response(
                            batch_response
                        )

                        combined_predictions.extend(
                            batch_parsed["predictions"]
                        )

                        break

                    except Exception as error:

                        print(
                            f"Batch attempt {attempt} failed:",
                            str(error)
                        )

                        if attempt < 3:
                            time.sleep(3)

                if batch_response is None:

                    experiment_failed = True
                    break

                # If the response was received but invalid JSON,
                # do not mark the experiment as completed.
                if attempt == 3:

                    try:
                        parse_json_response(batch_response)

                    except Exception:

                        experiment_failed = True
                        break

            if experiment_failed:

                print(
                    "Groq with data did not finish successfully. "
                    "It will remain eligible for retry."
                )

                continue

            raw_response = json.dumps({
                "predictions": combined_predictions
            })

        else:

            prompt = build_prompt(
                neighborhoods,
                actual_averages,
                include_data
            )

            raw_response = None

            for attempt in range(1, 4):

                try:

                    print(
                        f"Attempt {attempt}/3 for "
                        f"{experiment_key}"
                    )

                    raw_response = model_function(prompt)

                    break

                except Exception as error:

                    print(
                        f"Attempt {attempt} failed:",
                        str(error)
                    )

                    if attempt < 3:
                        time.sleep(3)

            if raw_response is None:

                print(
                    "\nExperiment failed after three attempts:",
                    experiment_key
                )

                continue

            try:

                parsed = parse_json_response(raw_response)

            except Exception as error:

                print(
                    "JSON parsing failed for",
                    experiment_key,
                    ":",
                    str(error)
                )

                print(
                    "The experiment will remain eligible for retry."
                )

                continue

        # Parse the combined response for the batched experiment.
        if experiment_key == "Groq_with_data":

            parsed = parse_json_response(raw_response)

        # Validate predictions.
        validation = validate_predictions(
            parsed,
            neighborhoods
        )

        valid_predictions = validation[
            "valid_predictions"
        ]

        # Calculate metrics.
        metrics = calculate_metrics(
            valid_predictions,
            actual_averages,
            actual_top5,
            validation["skipped_neighborhoods"],
            validation["invented_neighborhoods"]
        )

        # Store the experiment.
        all_answers["experiments"][experiment_key] = {

            "model": model_name,

            "condition": condition,

            "raw_response": raw_response,

            "predictions": valid_predictions,

            "validation": validation,

            "metrics": metrics
        }

        # Checkpoint immediately after the experiment.
        save_outputs(
            all_answers,
            actual_averages,
            actual_top5
        )

        print("\nExperiment completed:", experiment_key)

        print(
            "Valid predictions:",
            validation["valid_entry_count"]
        )

        print(
            "Spearman:",
            metrics["spearman_correlation"]
        )

        print(
            "Top-5 overlap:",
            metrics["top5_overlap_count"],
            "/5"
        )

        print(
            "Median percentage error:",
            metrics["median_percentage_error"]
        )

    # Final save after all experiments.
    save_outputs(
        all_answers,
        actual_averages,
        actual_top5
    )

    print("\n" + "=" * 60)

    print("TASK 3 EXPERIMENTS FINISHED")

    print("=" * 60)

    print("\nOutput files:")

    print(ANSWERS_FILE)

    print(COMPARISON_FILE)

    print(METRICS_FILE)


# ------------------------------------------------------------
# 10. RUN THE SCRIPT
# ------------------------------------------------------------

if __name__ == "__main__":

    main()