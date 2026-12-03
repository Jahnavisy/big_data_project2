"""
TASK 8: GROUNDED MONTHLY TRAVEL SUMMARIES

Uses the ranked Task 8 attraction and neighborhood CSVs to
generate traveler-friendly explanations with Groq.

The LLM receives only the selected attraction and neighborhood
data. Numerical claims are validated against that input.
"""

import os
import re
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv


load_dotenv()

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-120b"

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
    12: "December",
}

OUTPUT_FOLDER = Path("results")
MONTHS = list(range(1, 13))


def extract_numbers(text):
    return re.findall(
        r"(?<![A-Za-z])[-+]?\d[\d,]*(?:\.\d+)?%?",
        text
    )


def normalize_number(number):
    return number.replace(",", "").replace("%", "").strip()


def validate_summary(summary, attraction_data, neighborhood_data):
    source_numbers = set()

    for dataframe in (attraction_data, neighborhood_data):
        for value in dataframe.to_numpy().flatten():
            if pd.notna(value):
                source_numbers.update(
                    round(float(normalize_number(number)), 6)
                    for number in extract_numbers(str(value))
                )

    summary_numbers = {
        round(float(normalize_number(number)), 6)
        for number in extract_numbers(summary)
    }

    unsupported = summary_numbers - source_numbers
    return len(unsupported) == 0, unsupported


def generate_summary(attraction_data, neighborhood_data, month_name):
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        print("GROQ_API_KEY was not found in .env.")
        return None

    attraction_text = attraction_data.to_csv(index=False)
    neighborhood_text = neighborhood_data.to_csv(index=False)

    source_text = attraction_text + "\n" + neighborhood_text

    system_prompt = (
        "You are a responsible travel information assistant. "
        "Write a concise, traveler-friendly explanation of the supplied "
        "Seattle attractions and neighborhoods. Use only information "
        "present in the supplied CSV data. Do not invent facts, numerical "
        "claims, descriptions of attractions, or amenities. "
        "Do not describe neighborhoods as dangerous or safe, and do not "
        "infer personal safety or crime risk. Incident averages are "
        "contextual reported statistics, not measures of individual risk. "
        "Any numerical claim must use a numerical token exactly as it "
        "appears in the supplied CSVs. Do not calculate, round, estimate, "
        "or introduce new numbers. Discuss the attraction options, "
        "neighborhood comparisons, and nearby hotel availability and prices "
        "where supported. Keep the explanation readable and concise."
    )

    user_prompt = (
        f"Prepare a traveler-friendly Seattle summary for {month_name}. "
        "Use the supplied Top 10 attractions and Top 5 neighborhoods. "
        "Explain the attraction choices and hotel context, and compare "
        "neighborhoods using the provided information. Incident averages "
        "should be described responsibly without safety conclusions. "
        "Do not introduce unsupported numerical claims.\n\n"
        "TOP 10 ATTRACTIONS CSV:\n"
        f"{attraction_text}\n\n"
        "TOP 5 NEIGHBORHOODS CSV:\n"
        f"{neighborhood_text}"
    )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": GROQ_MODEL,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    for attempt in range(2):
        try:
            response = requests.post(
                GROQ_API_URL,
                headers=headers,
                json=payload,
                timeout=60,
            )
            response.raise_for_status()

            result = response.json()
            summary = result["choices"][0]["message"]["content"]

            valid, unsupported = validate_summary(
                summary, attraction_data, neighborhood_data
            )

            if valid:
                print(
                    f"{month_name}: numerical validation passed "
                    f"(attempt {attempt + 1})."
                )
                return summary, user_prompt

            print(
                f"{month_name}: validation failed "
                f"(attempt {attempt + 1})."
            )
            print("Unsupported numbers:", sorted(unsupported))

            if attempt == 0:
                payload["messages"].append({
                    "role": "assistant",
                    "content": summary,
                })
                payload["messages"].append({
                    "role": "user",
                    "content": (
                        "Rewrite the previous response. Use only numerical "
                        "tokens that appear exactly in the CSV data. Do not "
                        "calculate, round, or introduce other numbers."
                    ),
                })
                time.sleep(1)

        except Exception as error:
            print(f"Groq request failed: {error}")
            if attempt == 0:
                time.sleep(1)

    print(f"{month_name}: summary validation failed.")
    return None, user_prompt


def main():
    OUTPUT_FOLDER.mkdir(exist_ok=True)

    for month in MONTHS:
        month_name = MONTH_NAMES[month]

        attraction_file = (
            OUTPUT_FOLDER / f"t8_attractions_{month}.csv"
        )
        neighborhood_file = (
            OUTPUT_FOLDER / f"t8_neighbourhoods_{month}.csv"
        )

        attractions = pd.read_csv(attraction_file)
        neighborhoods = pd.read_csv(neighborhood_file)

        # Send only relevant columns to the LLM.
        attraction_data = attractions[[
            "rank",
            "name",
            "category",
            "neighborhood",
            "avg_monthly_incidents",
            "nearby_hotel_count",
            "cheapest_nearby_hotel",
            "cheapest_nearby_price",
        ]].copy()

        neighborhood_data = neighborhoods[[
            "rank",
            "normalized_neighborhood",
            "attraction_count",
            "avg_monthly_incidents",
            "hotels_within_budget",
            "median_nightly_price",
        ]].copy()

        summary, prompt = generate_summary(
            attraction_data,
            neighborhood_data,
            month_name,
        )

        # Save the prompt as evidence of the LLM input.
        prompt_file = (
            OUTPUT_FOLDER / f"t8_prompt_{month}.txt"
        )
        prompt_file.write_text(prompt, encoding="utf-8")

        output_file = (
            OUTPUT_FOLDER / f"t8_summary_{month}.md"
        )

        if summary:
            markdown = (
                f"# Seattle Travel Summary — {month_name}\n\n"
                f"{summary}\n"
            )
        else:
            markdown = (
                f"# Seattle Travel Summary — {month_name}\n\n"
                "The generated explanation did not pass numerical "
                "validation. The tables are included for reference.\n\n"
                "## Top 10 Attractions\n\n"
                f"{attraction_data.to_markdown(index=False)}\n\n"
                "## Top 5 Neighborhoods\n\n"
                f"{neighborhood_data.to_markdown(index=False)}\n"
            )

        output_file.write_text(markdown, encoding="utf-8")

        print(f"Summary saved: {output_file}")
        print(f"Prompt saved: {prompt_file}")


if __name__ == "__main__":
    main()
