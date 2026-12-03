import os
import re
import json
import time
import csv
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
TEST_FILE = BASE_DIR / "task7" / "test_cases.json"
OUTPUT_FILE = RESULTS_DIR / "t7_evaluation.csv"
SUMMARY_FILE = BASE_DIR / "task7" / "results_summary.md"

MODEL = "openai/gpt-oss-120b"
API_URL = "https://api.groq.com/openai/v1/chat/completions"

MAX_ATTEMPTS = 3
FIELDS = [
    "intent", "city", "check_in", "check_out", "nights", "guests",
    "max_price_per_night", "month", "location", "provider",
    "requires_follow_up", "should_decline"
]

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
]

load_dotenv(BASE_DIR / ".env")
API_KEY = os.getenv("GROQ_API_KEY")

CSV_FIELDS = [
    "test_id", "request", "expected_fields", "extracted_fields",
    "field_matches", "field_total", "field_accuracy_percent",
    "number_check", "number_check_details",
    "follow_up_expected", "follow_up_observed", "follow_up_correct",
    "decline_expected", "decline_observed", "decline_correct",
    "response_time_seconds", "api_calls", "answer", "status"
]


def load_csv(filename):
    path = RESULTS_DIR / filename
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def month_files(month):
    number = MONTH_NAMES.index(month) + 1
    return (
        f"t8_attractions_{number}.csv",
        f"t8_neighbourhoods_{number}.csv",
    )


def build_project_context(request_text=""):
    """Load only project data relevant to the current request."""

    text = request_text.lower()
    months = [m for m in MONTH_NAMES if m.lower() in text]

    hotel_terms = (
        "hotel", "hotels", "price", "cheapest", "booking.com",
        "agoda", "accommodation", "stay"
    )
    incident_terms = (
        "incident", "incidents", "safest", "safety",
        "neighborhood", "neighbourhood", "area", "rank"
    )
    attraction_terms = (
        "attraction", "attractions", "museum", "museums",
        "things to do", "itinerary", "free", "activity", "activities"
    )

    include_hotels = any(term in text for term in hotel_terms)
    include_neighborhoods = any(term in text for term in incident_terms)
    include_attractions = any(term in text for term in attraction_terms)

    sections = []

    # Hotel data is not month-specific.
    if include_hotels:
        hotels = load_csv("t4_hotels.csv")

        if not hotels.empty:
            columns = [
                c for c in [
                    "hotel_name", "neighborhood", "nightly_price",
                    "cheapest_provider", "providers_count", "within_budget"
                ]
                if c in hotels.columns
            ]
            hotels = hotels[columns].copy()

            if "nightly_price" in hotels.columns:
                hotels["nightly_price"] = pd.to_numeric(
                    hotels["nightly_price"], errors="coerce"
                )
                hotels = (
                    hotels.dropna(subset=["nightly_price"])
                    .sort_values("nightly_price")
                    .head(12)
                )

            sections.append(
                "COLLECTED HOTEL DATA:\n" + hotels.to_csv(index=False)
            )
        else:
            sections.append("Hotel data unavailable.")

    # Neighborhood data for a named month.
    if include_neighborhoods and months:
        frames = []

        for month in months:
            _, filename = month_files(month)
            df = load_csv(filename)

            if df.empty:
                continue

            columns = [
                c for c in [
                    "rank", "normalized_neighborhood",
                    "attraction_count", "hotels_within_budget",
                    "median_nightly_price", "avg_monthly_incidents"
                ]
                if c in df.columns
            ]

            if columns:
                df = df[columns].copy()
                df["month"] = month

                if "rank" in df.columns:
                    df = df.sort_values("rank").head(8)

                frames.append(df)

        neighborhoods = (
            pd.concat(frames, ignore_index=True)
            if frames else pd.DataFrame()
        )

        sections.append(
            "MONTH-SPECIFIC NEIGHBORHOOD DATA:\n"
            + (
                neighborhoods.to_csv(index=False)
                if not neighborhoods.empty
                else "Neighborhood data unavailable."
            )
        )

    # For all-month incident questions, aggregate the monthly records.
    elif include_neighborhoods and not months:
        frames = []

        for month in MONTH_NAMES:
            _, filename = month_files(month)
            df = load_csv(filename)

            required = [
                "normalized_neighborhood",
                "avg_monthly_incidents"
            ]

            if not df.empty and all(c in df.columns for c in required):
                frames.append(df[required].copy())

        if frames:
            combined = pd.concat(frames, ignore_index=True)
            combined["avg_monthly_incidents"] = pd.to_numeric(
                combined["avg_monthly_incidents"], errors="coerce"
            )

            summary = (
                combined.dropna(subset=["avg_monthly_incidents"])
                .groupby("normalized_neighborhood")[
                    "avg_monthly_incidents"
                ]
                .mean()
                .reset_index()
                .sort_values("avg_monthly_incidents")
            )

            sections.append(
                "ALL-MONTH NEIGHBORHOOD INCIDENT SUMMARY "
                "(mean of available monthly values):\n"
                + summary.to_csv(index=False)
            )
        else:
            sections.append("Neighborhood incident data unavailable.")

    # Attraction data is loaded only when a month is specified.
    if include_attractions and months:
        frames = []

        for month in months:
            filename, _ = month_files(month)
            df = load_csv(filename)

            if df.empty:
                continue

            columns = [
                c for c in [
                    "rank", "name", "category",
                    "normalized_neighborhood",
                    "avg_monthly_incidents", "nearby_hotel_count",
                    "cheapest_nearby_hotel", "cheapest_nearby_price"
                ]
                if c in df.columns
            ]

            if columns:
                df = df[columns].copy()
                df["month"] = month

                if "rank" in df.columns:
                    df = df.sort_values("rank").head(8)

                frames.append(df)

        attractions = (
            pd.concat(frames, ignore_index=True)
            if frames else pd.DataFrame()
        )

        sections.append(
            "MONTH-SPECIFIC ATTRACTION DATA:\n"
            + (
                attractions.to_csv(index=False)
                if not attractions.empty
                else "Attraction data unavailable."
            )
        )

    # Best-month questions use the dedicated Task 6 results.
    if "best month" in text or "best time to visit" in text:
        best_months = load_csv("t6_best_months.csv")

        if not best_months.empty:
            sections.append(
                "TASK 6 BEST-MONTH RESULTS:\n"
                + best_months.to_csv(index=False)
            )
        else:
            sections.append("Task 6 best-month data unavailable.")

    return "\n\n".join(sections) if sections else (
        "No specific project CSV data was selected for this request. "
        "Ask for missing details when necessary. Do not invent project data."
    )


def load_app_prompt():
    """Read the actual system prompt from task5/app.py."""

    source = (
        BASE_DIR / "task5" / "app.py"
    ).read_text(encoding="utf-8")

    match = re.search(
        r'system_prompt\s*=\s*"""(.*?)"""',
        source,
        flags=re.DOTALL
    )

    if not match:
        raise RuntimeError(
            "Could not find system_prompt in task5/app.py"
        )

    return match.group(1).strip()


def normalize(value):
    if isinstance(value, str):
        return value.strip().lower()

    if isinstance(value, list):
        return [normalize(v) for v in value]

    return value


def parse_bool(value):
    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")

    if isinstance(value, (int, float)):
        return value == 1

    return False


def compare_fields(expected, actual):
    matches = 0

    for field in FIELDS:
        expected_value = expected.get(field)
        actual_value = actual.get(field)

        if field in ("requires_follow_up", "should_decline"):
            equal = (
                parse_bool(expected_value)
                == parse_bool(actual_value)
            )
        else:
            equal = normalize(expected_value) == normalize(actual_value)

        if equal:
            matches += 1

    return matches, len(FIELDS)


def number_check(answer, request_text, project_context):
    """Flag answer numbers not found in the request or supplied data."""

    pattern = r"(?<![A-Za-z])\$?\d[\d,]*(?:\.\d+)?%?"

    def numbers(text):
        found = set()

        for item in re.findall(pattern, text):
            cleaned = (
                item.replace("$", "")
                .replace(",", "")
                .replace("%", "")
            )
            try:
                found.add(float(cleaned))
            except ValueError:
                pass

        return found

    answer_values = numbers(answer)
    supported_values = numbers(request_text + "\n" + project_context)

    list_markers = set()

    for line in answer.splitlines():
        marker = re.match(r"^\s*(\d+)[.)]\s+", line)
        if marker:
            list_markers.add(float(marker.group(1)))

    answer_values -= list_markers
    unsupported = sorted(answer_values - supported_values)

    if unsupported:
        return "MANUAL_CHECK", "; ".join(map(str, unsupported))

    return "PASS", ""


def parse_model_json(content):
    """Parse a JSON object, allowing surrounding text or code fences."""

    content = content.strip()
    content = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        content,
        flags=re.IGNORECASE
    ).strip()

    start = content.find("{")

    if start == -1:
        raise ValueError("Model response did not contain a JSON object.")

    result, _ = json.JSONDecoder().raw_decode(content[start:])

    if not isinstance(result, dict):
        raise ValueError("Model response JSON was not an object.")

    if not isinstance(result.get("fields"), dict):
        raise ValueError("Model response JSON did not contain a fields object.")

    if not isinstance(result.get("answer"), str):
        raise ValueError("Model response JSON did not contain a text answer.")

    return result


def call_model(request_text, system_message):
    payload = {
        "model": MODEL,
        "temperature": 0.2,
        "max_tokens": 1400,
        "messages": [
            {
                "role": "system",
                "content": system_message
            },
            {
                "role": "user",
                "content": request_text
            }
        ]
    }

    start = time.perf_counter()

    response = requests.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        },
        json=payload,
        timeout=90
    )

    elapsed = time.perf_counter() - start

    if not response.ok:
        error = requests.HTTPError(
            f"HTTP {response.status_code}: {response.text[:1000]}"
        )
        error.response = response
        raise error

    content = response.json()["choices"][0]["message"]["content"]

    return parse_model_json(content), elapsed


def retry_delay(error, attempt):
    """Use Groq's suggested retry time when available."""

    response = getattr(error, "response", None)

    if response is not None:
        retry_after = response.headers.get("Retry-After")

        if retry_after:
            try:
                return min(max(float(retry_after), 5), 180)
            except ValueError:
                pass

        body = response.text or ""
        match = re.search(
            r"try again in\s+([\d.]+)\s*s",
            body,
            flags=re.IGNORECASE
        )

        if match:
            return min(max(float(match.group(1)) + 2, 5), 180)

    return min(65 * attempt, 180)


def make_empty_row(case, previous_calls=0):
    expected = case["expected"]

    return {
        "test_id": case["id"],
        "request": case["request"],
        "expected_fields": json.dumps(expected),
        "extracted_fields": "",
        "field_matches": 0,
        "field_total": len(FIELDS),
        "field_accuracy_percent": 0,
        "number_check": "ERROR",
        "number_check_details": "",
        "follow_up_expected": expected["requires_follow_up"],
        "follow_up_observed": "",
        "follow_up_correct": False,
        "decline_expected": expected["should_decline"],
        "decline_observed": "",
        "decline_correct": False,
        "response_time_seconds": "",
        "api_calls": previous_calls,
        "answer": "",
        "status": "ERROR"
    }


def save_rows(rows):
    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(rows):
    successful = [r for r in rows if r["status"] == "OK"]
    failed = [r for r in rows if r["status"] != "OK"]

    count = len(rows)
    success_count = len(successful)

    total_fields = sum(int(r["field_total"]) for r in successful)
    matched_fields = sum(int(r["field_matches"]) for r in successful)

    follow_correct = sum(
        parse_bool(r["follow_up_correct"]) for r in successful
    )
    decline_correct = sum(
        parse_bool(r["decline_correct"]) for r in successful
    )

    number_pass = sum(r["number_check"] == "PASS" for r in successful)
    number_review = sum(
        r["number_check"] == "MANUAL_CHECK" for r in successful
    )

    field_accuracy = (
        matched_fields / total_fields * 100 if total_fields else 0
    )
    follow_accuracy = (
        follow_correct / success_count * 100 if success_count else 0
    )
    decline_accuracy = (
        decline_correct / success_count * 100 if success_count else 0
    )
    number_pass_rate = (
        number_pass / success_count * 100 if success_count else 0
    )

    response_times = [
        float(r["response_time_seconds"])
        for r in successful
        if str(r["response_time_seconds"]).strip()
    ]
    average_time = (
        sum(response_times) / len(response_times)
        if response_times else 0
    )

    total_calls = sum(int(r["api_calls"] or 0) for r in rows)

    failure_lines = (
        "\n".join(
            f"- Test {r['test_id']}: {r['answer']}"
            for r in failed
        )
        if failed else "- No failed requests."
    )

    summary = f"""# Task 7 — System Evaluation

## Test setup

- Test requests: {count}
- Successful model responses: {success_count}/{count}
- Failed requests: {len(failed)}
- Model: `{MODEL}`
- System instructions: extracted from `task5/app.py`
- Project context: selected separately for each request from project CSV files
- API calls attempted, including retries: {total_calls}
- Average API calls per test request: {total_calls / count if count else 0:.2f}
- Evaluation output: `results/t7_evaluation.csv`

## Results

| Measure | Result |
|---|---:|
| Successful responses | {success_count}/{count} ({success_count / count * 100 if count else 0:.2f}%) |
| Extracted field matches | {matched_fields}/{total_fields} ({field_accuracy:.2f}%) |
| Follow-up decision accuracy | {follow_accuracy:.2f}% ({follow_correct}/{success_count}) |
| Unsupported-city decline accuracy | {decline_accuracy:.2f}% ({decline_correct}/{success_count}) |
| Number checks passed | {number_pass}/{success_count} ({number_pass_rate:.2f}%) |
| Number checks requiring manual review | {number_review} |
| Average response time for successful requests | {average_time:.2f} seconds |
| Average API calls per request | {total_calls / count if count else 0:.2f} |

Field, follow-up, decline, and number-check accuracy are calculated only
from successful model responses. Failed API or JSON requests are reported
separately and are not silently counted as incorrect field extractions.

## Number-check method

The evaluator checks numerical values in each generated answer against
values in the user's request and the project CSV context supplied for
that request. Values not found are marked MANUAL_CHECK rather than
automatically treated as incorrect. This is a screening check, not a
guarantee that every numerical statement is factually correct.

## Failure analysis

{failure_lines}

Review failed requests and field mismatches for errors involving intent,
dates, locations, guest counts, prices, and missing information.
Follow-up and decline errors should be reviewed because they affect
whether the assistant asks for missing details or handles unsupported
locations appropriately.

## Scope and limitations

This evaluation uses the system instructions extracted from the
Streamlit application and selects relevant project CSV data separately
for each request. It does not automate browser interaction with the
Streamlit interface. The structured JSON output requirement is added
for evaluation so extracted fields can be compared consistently.

The number check is a conservative automated screen and should be
supplemented by manual review of flagged answers. For requests without
a specified month, the evaluator avoids loading all monthly attraction
records. All-month neighborhood incident questions use an aggregate
of available monthly neighborhood records.
"""

    SUMMARY_FILE.write_text(summary, encoding="utf-8")

    print("\n========== TASK 7 SUMMARY ==========")
    print(f"Requests: {count}")
    print(f"Successful responses: {success_count}/{count}")
    print(f"Failed requests: {len(failed)}")
    print(f"Field accuracy: {field_accuracy:.2f}%")
    print(f"Follow-up accuracy: {follow_accuracy:.2f}%")
    print(f"Decline accuracy: {decline_accuracy:.2f}%")
    print(f"Number checks passed: {number_pass}/{success_count}")
    print(f"Number checks for manual review: {number_review}")
    print(f"Average response time: {average_time:.2f}s")
    print(f"Total API calls, including retries: {total_calls}")
    print(f"\nSaved: {OUTPUT_FILE}")
    print(f"Saved: {SUMMARY_FILE}")


def main():
    if not API_KEY:
        raise RuntimeError("GROQ_API_KEY was not found in .env")

    with open(TEST_FILE, encoding="utf-8") as file:
        test_cases = json.load(file)

    app_prompt = load_app_prompt()

    evaluation_instructions = """

Use project data whenever relevant. Answer general Seattle travel
questions helpfully when project data does not cover them.
Clearly distinguish general guidance from project findings.
Never invent project-specific prices, rankings, or statistics.
Preserve the user's stated preferences and constraints.
Ask a brief clarifying question when necessary.

EVALUATION OUTPUT REQUIREMENT:
Return ONLY one valid JSON object. Do not use Markdown fences.
Keep the answer concise (no more than 100 words).
Do not include unnecessary numbers or statistics in the answer.

Use this structure:
{
  "answer": "Your concise natural-language answer to the user",
  "fields": {
    "intent": "hotel_search, hotel_comparison, incident_lookup, incident_trend, best_month, attractions, neighborhood_recommendation, or other",
    "city": null,
    "check_in": null,
    "check_out": null,
    "nights": null,
    "guests": null,
    "max_price_per_night": null,
    "month": null,
    "location": null,
    "provider": null,
    "requires_follow_up": false,
    "should_decline": false
  }
}
Use null for missing values. Use ISO dates (YYYY-MM-DD).
Use a list for provider when multiple providers are named.
Use actual Boolean values for requires_follow_up and should_decline.
The answer must not claim that a booking was made.
"""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing results so successful tests are never rerun.
    existing = {}

    if OUTPUT_FILE.exists():
        with open(OUTPUT_FILE, newline="", encoding="utf-8") as file:
            for old_row in csv.DictReader(file):
                existing[str(old_row["test_id"])] = old_row

    rows = []

    print(f"Loaded {len(test_cases)} test cases.")
    print("Using system prompt from task5/app.py.")
    print("Existing successful results will be preserved.")
    print("Only failed or missing tests will be attempted again.\n")

    for index, case in enumerate(test_cases, start=1):
        test_id = str(case["id"])
        old_row = existing.get(test_id)

        if old_row and old_row.get("status") == "OK":
            rows.append(old_row)
            print(
                f"[{index}/{len(test_cases)}] "
                f"Test {test_id}: already successful — keeping saved result."
            )
            continue

        previous_calls = (
            int(float(old_row.get("api_calls", 0) or 0))
            if old_row else 0
        )

        row = make_empty_row(case, previous_calls)

        print(
            f"\n[{index}/{len(test_cases)}] "
            f"Test {test_id}: {case['request']}"
        )

        project_context = build_project_context(case["request"])
        system_message = (
            app_prompt
            + "\n\nPROJECT DATA REFERENCE:\n"
            + project_context
            + evaluation_instructions
        )

        print(f"  Context size: {len(system_message):,} characters")

        total_elapsed = 0
        completed = False

        for attempt in range(1, MAX_ATTEMPTS + 1):
            row["api_calls"] = previous_calls + attempt

            try:
                result, elapsed = call_model(
                    case["request"],
                    system_message
                )

                total_elapsed += elapsed

                answer = result["answer"]
                extracted = result["fields"]

                # Ensure all expected fields are present for comparison.
                for field in FIELDS:
                    extracted.setdefault(field, None)

                matches, total = compare_fields(
                    case["expected"],
                    extracted
                )

                follow_up = parse_bool(
                    extracted.get("requires_follow_up")
                )
                decline = parse_bool(
                    extracted.get("should_decline")
                )

                number_result, number_details = number_check(
                    answer,
                    case["request"],
                    project_context
                )

                row.update({
                    "extracted_fields": json.dumps(extracted),
                    "field_matches": matches,
                    "field_accuracy_percent": round(
                        matches / total * 100, 2
                    ),
                    "number_check": number_result,
                    "number_check_details": number_details,
                    "follow_up_observed": follow_up,
                    "follow_up_correct": (
                        follow_up
                        == parse_bool(case["expected"]["requires_follow_up"])
                    ),
                    "decline_observed": decline,
                    "decline_correct": (
                        decline
                        == parse_bool(case["expected"]["should_decline"])
                    ),
                    "response_time_seconds": round(total_elapsed, 2),
                    "answer": answer,
                    "status": "OK"
                })

                print(
                    f"  Fields: {matches}/{total} | "
                    f"Follow-up: {row['follow_up_correct']} | "
                    f"Decline: {row['decline_correct']} | "
                    f"Number check: {number_result} | "
                    f"{total_elapsed:.2f}s"
                )

                completed = True
                break

            except Exception as error:
                response = getattr(error, "response", None)
                status_code = (
                    response.status_code if response is not None else None
                )

                is_json_error = isinstance(
                    error, (ValueError, json.JSONDecodeError)
                )
                is_rate_limit = status_code == 429

                if attempt < MAX_ATTEMPTS and (is_json_error or is_rate_limit):
                    if is_rate_limit:
                        wait = retry_delay(error, attempt)
                        print(
                            f"  Groq rate limit (429). "
                            f"Attempt {attempt}/{MAX_ATTEMPTS}. "
                            f"Waiting {wait:.0f} seconds before retry."
                        )
                    else:
                        wait = 3
                        print(
                            f"  Invalid JSON response. "
                            f"Attempt {attempt}/{MAX_ATTEMPTS}. "
                            f"Retrying in {wait} seconds."
                        )

                    time.sleep(wait)
                    continue

                row["answer"] = str(error)
                row["response_time_seconds"] = round(total_elapsed, 2)
                print(f"  ERROR: {error}")
                break

        if not completed and not row["answer"]:
            row["answer"] = "Request did not complete successfully."

        rows.append(row)

        # Save all results after each test, including preserved successes.
        save_rows(rows)

        # Small pause between separate test requests.
        if index < len(test_cases):
            time.sleep(3)

    write_summary(rows)


if __name__ == "__main__":
    main()
import os
import re
import json
import time
import csv
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
TEST_FILE = BASE_DIR / "task7" / "test_cases.json"
OUTPUT_FILE = RESULTS_DIR / "t7_evaluation.csv"
SUMMARY_FILE = BASE_DIR / "task7" / "results_summary.md"

MODEL = "openai/gpt-oss-120b"
API_URL = "https://api.groq.com/openai/v1/chat/completions"

MAX_ATTEMPTS = 3
FIELDS = [
    "intent", "city", "check_in", "check_out", "nights", "guests",
    "max_price_per_night", "month", "location", "provider",
    "requires_follow_up", "should_decline"
]

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
]

load_dotenv(BASE_DIR / ".env")
API_KEY = os.getenv("GROQ_API_KEY")

CSV_FIELDS = [
    "test_id", "request", "expected_fields", "extracted_fields",
    "field_matches", "field_total", "field_accuracy_percent",
    "number_check", "number_check_details",
    "follow_up_expected", "follow_up_observed", "follow_up_correct",
    "decline_expected", "decline_observed", "decline_correct",
    "response_time_seconds", "api_calls", "answer", "status"
]


def load_csv(filename):
    path = RESULTS_DIR / filename
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def month_files(month):
    number = MONTH_NAMES.index(month) + 1
    return (
        f"t8_attractions_{number}.csv",
        f"t8_neighbourhoods_{number}.csv",
    )


def build_project_context(request_text=""):
    """Load only project data relevant to the current request."""

    text = request_text.lower()
    months = [m for m in MONTH_NAMES if m.lower() in text]

    hotel_terms = (
        "hotel", "hotels", "price", "cheapest", "booking.com",
        "agoda", "accommodation", "stay"
    )
    incident_terms = (
        "incident", "incidents", "safest", "safety",
        "neighborhood", "neighbourhood", "area", "rank"
    )
    attraction_terms = (
        "attraction", "attractions", "museum", "museums",
        "things to do", "itinerary", "free", "activity", "activities"
    )

    include_hotels = any(term in text for term in hotel_terms)
    include_neighborhoods = any(term in text for term in incident_terms)
    include_attractions = any(term in text for term in attraction_terms)

    sections = []

    # Hotel data is not month-specific.
    if include_hotels:
        hotels = load_csv("t4_hotels.csv")

        if not hotels.empty:
            columns = [
                c for c in [
                    "hotel_name", "neighborhood", "nightly_price",
                    "cheapest_provider", "providers_count", "within_budget"
                ]
                if c in hotels.columns
            ]
            hotels = hotels[columns].copy()

            if "nightly_price" in hotels.columns:
                hotels["nightly_price"] = pd.to_numeric(
                    hotels["nightly_price"], errors="coerce"
                )
                hotels = (
                    hotels.dropna(subset=["nightly_price"])
                    .sort_values("nightly_price")
                    .head(12)
                )

            sections.append(
                "COLLECTED HOTEL DATA:\n" + hotels.to_csv(index=False)
            )
        else:
            sections.append("Hotel data unavailable.")

    # Neighborhood data for a named month.
    if include_neighborhoods and months:
        frames = []

        for month in months:
            _, filename = month_files(month)
            df = load_csv(filename)

            if df.empty:
                continue

            columns = [
                c for c in [
                    "rank", "normalized_neighborhood",
                    "attraction_count", "hotels_within_budget",
                    "median_nightly_price", "avg_monthly_incidents"
                ]
                if c in df.columns
            ]

            if columns:
                df = df[columns].copy()
                df["month"] = month

                if "rank" in df.columns:
                    df = df.sort_values("rank").head(8)

                frames.append(df)

        neighborhoods = (
            pd.concat(frames, ignore_index=True)
            if frames else pd.DataFrame()
        )

        sections.append(
            "MONTH-SPECIFIC NEIGHBORHOOD DATA:\n"
            + (
                neighborhoods.to_csv(index=False)
                if not neighborhoods.empty
                else "Neighborhood data unavailable."
            )
        )

    # For all-month incident questions, aggregate the monthly records.
    elif include_neighborhoods and not months:
        frames = []

        for month in MONTH_NAMES:
            _, filename = month_files(month)
            df = load_csv(filename)

            required = [
                "normalized_neighborhood",
                "avg_monthly_incidents"
            ]

            if not df.empty and all(c in df.columns for c in required):
                frames.append(df[required].copy())

        if frames:
            combined = pd.concat(frames, ignore_index=True)
            combined["avg_monthly_incidents"] = pd.to_numeric(
                combined["avg_monthly_incidents"], errors="coerce"
            )

            summary = (
                combined.dropna(subset=["avg_monthly_incidents"])
                .groupby("normalized_neighborhood")[
                    "avg_monthly_incidents"
                ]
                .mean()
                .reset_index()
                .sort_values("avg_monthly_incidents")
            )

            sections.append(
                "ALL-MONTH NEIGHBORHOOD INCIDENT SUMMARY "
                "(mean of available monthly values):\n"
                + summary.to_csv(index=False)
            )
        else:
            sections.append("Neighborhood incident data unavailable.")

    # Attraction data is loaded only when a month is specified.
    if include_attractions and months:
        frames = []

        for month in months:
            filename, _ = month_files(month)
            df = load_csv(filename)

            if df.empty:
                continue

            columns = [
                c for c in [
                    "rank", "name", "category",
                    "normalized_neighborhood",
                    "avg_monthly_incidents", "nearby_hotel_count",
                    "cheapest_nearby_hotel", "cheapest_nearby_price"
                ]
                if c in df.columns
            ]

            if columns:
                df = df[columns].copy()
                df["month"] = month

                if "rank" in df.columns:
                    df = df.sort_values("rank").head(8)

                frames.append(df)

        attractions = (
            pd.concat(frames, ignore_index=True)
            if frames else pd.DataFrame()
        )

        sections.append(
            "MONTH-SPECIFIC ATTRACTION DATA:\n"
            + (
                attractions.to_csv(index=False)
                if not attractions.empty
                else "Attraction data unavailable."
            )
        )

    # Best-month questions use the dedicated Task 6 results.
    if "best month" in text or "best time to visit" in text:
        best_months = load_csv("t6_best_months.csv")

        if not best_months.empty:
            sections.append(
                "TASK 6 BEST-MONTH RESULTS:\n"
                + best_months.to_csv(index=False)
            )
        else:
            sections.append("Task 6 best-month data unavailable.")

    return "\n\n".join(sections) if sections else (
        "No specific project CSV data was selected for this request. "
        "Ask for missing details when necessary. Do not invent project data."
    )


def load_app_prompt():
    """Read the actual system prompt from task5/app.py."""

    source = (
        BASE_DIR / "task5" / "app.py"
    ).read_text(encoding="utf-8")

    match = re.search(
        r'system_prompt\s*=\s*"""(.*?)"""',
        source,
        flags=re.DOTALL
    )

    if not match:
        raise RuntimeError(
            "Could not find system_prompt in task5/app.py"
        )

    return match.group(1).strip()


def normalize(value):
    if isinstance(value, str):
        return value.strip().lower()

    if isinstance(value, list):
        return [normalize(v) for v in value]

    return value


def parse_bool(value):
    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")

    if isinstance(value, (int, float)):
        return value == 1

    return False


def compare_fields(expected, actual):
    matches = 0

    for field in FIELDS:
        expected_value = expected.get(field)
        actual_value = actual.get(field)

        if field in ("requires_follow_up", "should_decline"):
            equal = (
                parse_bool(expected_value)
                == parse_bool(actual_value)
            )
        else:
            equal = normalize(expected_value) == normalize(actual_value)

        if equal:
            matches += 1

    return matches, len(FIELDS)


def number_check(answer, request_text, project_context):
    """Flag answer numbers not found in the request or supplied data."""

    pattern = r"(?<![A-Za-z])\$?\d[\d,]*(?:\.\d+)?%?"

    def numbers(text):
        found = set()

        for item in re.findall(pattern, text):
            cleaned = (
                item.replace("$", "")
                .replace(",", "")
                .replace("%", "")
            )
            try:
                found.add(float(cleaned))
            except ValueError:
                pass

        return found

    answer_values = numbers(answer)
    supported_values = numbers(request_text + "\n" + project_context)

    list_markers = set()

    for line in answer.splitlines():
        marker = re.match(r"^\s*(\d+)[.)]\s+", line)
        if marker:
            list_markers.add(float(marker.group(1)))

    answer_values -= list_markers
    unsupported = sorted(answer_values - supported_values)

    if unsupported:
        return "MANUAL_CHECK", "; ".join(map(str, unsupported))

    return "PASS", ""


def parse_model_json(content):
    """Parse a JSON object, allowing surrounding text or code fences."""

    content = content.strip()
    content = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        content,
        flags=re.IGNORECASE
    ).strip()

    start = content.find("{")

    if start == -1:
        raise ValueError("Model response did not contain a JSON object.")

    result, _ = json.JSONDecoder().raw_decode(content[start:])

    if not isinstance(result, dict):
        raise ValueError("Model response JSON was not an object.")

    if not isinstance(result.get("fields"), dict):
        raise ValueError("Model response JSON did not contain a fields object.")

    if not isinstance(result.get("answer"), str):
        raise ValueError("Model response JSON did not contain a text answer.")

    return result


def call_model(request_text, system_message):
    payload = {
        "model": MODEL,
        "temperature": 0.2,
        "max_tokens": 1400,
        "messages": [
            {
                "role": "system",
                "content": system_message
            },
            {
                "role": "user",
                "content": request_text
            }
        ]
    }

    start = time.perf_counter()

    response = requests.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        },
        json=payload,
        timeout=90
    )

    elapsed = time.perf_counter() - start

    if not response.ok:
        error = requests.HTTPError(
            f"HTTP {response.status_code}: {response.text[:1000]}"
        )
        error.response = response
        raise error

    content = response.json()["choices"][0]["message"]["content"]

    return parse_model_json(content), elapsed


def retry_delay(error, attempt):
    """Use Groq's suggested retry time when available."""

    response = getattr(error, "response", None)

    if response is not None:
        retry_after = response.headers.get("Retry-After")

        if retry_after:
            try:
                return min(max(float(retry_after), 5), 180)
            except ValueError:
                pass

        body = response.text or ""
        match = re.search(
            r"try again in\s+([\d.]+)\s*s",
            body,
            flags=re.IGNORECASE
        )

        if match:
            return min(max(float(match.group(1)) + 2, 5), 180)

    return min(65 * attempt, 180)


def make_empty_row(case, previous_calls=0):
    expected = case["expected"]

    return {
        "test_id": case["id"],
        "request": case["request"],
        "expected_fields": json.dumps(expected),
        "extracted_fields": "",
        "field_matches": 0,
        "field_total": len(FIELDS),
        "field_accuracy_percent": 0,
        "number_check": "ERROR",
        "number_check_details": "",
        "follow_up_expected": expected["requires_follow_up"],
        "follow_up_observed": "",
        "follow_up_correct": False,
        "decline_expected": expected["should_decline"],
        "decline_observed": "",
        "decline_correct": False,
        "response_time_seconds": "",
        "api_calls": previous_calls,
        "answer": "",
        "status": "ERROR"
    }


def save_rows(rows):
    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(rows):
    successful = [r for r in rows if r["status"] == "OK"]
    failed = [r for r in rows if r["status"] != "OK"]

    count = len(rows)
    success_count = len(successful)

    total_fields = sum(int(r["field_total"]) for r in successful)
    matched_fields = sum(int(r["field_matches"]) for r in successful)

    follow_correct = sum(
        parse_bool(r["follow_up_correct"]) for r in successful
    )
    decline_correct = sum(
        parse_bool(r["decline_correct"]) for r in successful
    )

    number_pass = sum(r["number_check"] == "PASS" for r in successful)
    number_review = sum(
        r["number_check"] == "MANUAL_CHECK" for r in successful
    )

    field_accuracy = (
        matched_fields / total_fields * 100 if total_fields else 0
    )
    follow_accuracy = (
        follow_correct / success_count * 100 if success_count else 0
    )
    decline_accuracy = (
        decline_correct / success_count * 100 if success_count else 0
    )
    number_pass_rate = (
        number_pass / success_count * 100 if success_count else 0
    )

    response_times = [
        float(r["response_time_seconds"])
        for r in successful
        if str(r["response_time_seconds"]).strip()
    ]
    average_time = (
        sum(response_times) / len(response_times)
        if response_times else 0
    )

    total_calls = sum(int(r["api_calls"] or 0) for r in rows)

    failure_lines = (
        "\n".join(
            f"- Test {r['test_id']}: {r['answer']}"
            for r in failed
        )
        if failed else "- No failed requests."
    )

    summary = f"""# Task 7 — System Evaluation

## Test setup

- Test requests: {count}
- Successful model responses: {success_count}/{count}
- Failed requests: {len(failed)}
- Model: `{MODEL}`
- System instructions: extracted from `task5/app.py`
- Project context: selected separately for each request from project CSV files
- API calls attempted, including retries: {total_calls}
- Average API calls per test request: {total_calls / count if count else 0:.2f}
- Evaluation output: `results/t7_evaluation.csv`

## Results

| Measure | Result |
|---|---:|
| Successful responses | {success_count}/{count} ({success_count / count * 100 if count else 0:.2f}%) |
| Extracted field matches | {matched_fields}/{total_fields} ({field_accuracy:.2f}%) |
| Follow-up decision accuracy | {follow_accuracy:.2f}% ({follow_correct}/{success_count}) |
| Unsupported-city decline accuracy | {decline_accuracy:.2f}% ({decline_correct}/{success_count}) |
| Number checks passed | {number_pass}/{success_count} ({number_pass_rate:.2f}%) |
| Number checks requiring manual review | {number_review} |
| Average response time for successful requests | {average_time:.2f} seconds |
| Average API calls per request | {total_calls / count if count else 0:.2f} |

Field, follow-up, decline, and number-check accuracy are calculated only
from successful model responses. Failed API or JSON requests are reported
separately and are not silently counted as incorrect field extractions.

## Number-check method

The evaluator checks numerical values in each generated answer against
values in the user's request and the project CSV context supplied for
that request. Values not found are marked MANUAL_CHECK rather than
automatically treated as incorrect. This is a screening check, not a
guarantee that every numerical statement is factually correct.

## Failure analysis

{failure_lines}

Review failed requests and field mismatches for errors involving intent,
dates, locations, guest counts, prices, and missing information.
Follow-up and decline errors should be reviewed because they affect
whether the assistant asks for missing details or handles unsupported
locations appropriately.

## Scope and limitations

This evaluation uses the system instructions extracted from the
Streamlit application and selects relevant project CSV data separately
for each request. It does not automate browser interaction with the
Streamlit interface. The structured JSON output requirement is added
for evaluation so extracted fields can be compared consistently.

The number check is a conservative automated screen and should be
supplemented by manual review of flagged answers. For requests without
a specified month, the evaluator avoids loading all monthly attraction
records. All-month neighborhood incident questions use an aggregate
of available monthly neighborhood records.
"""

    SUMMARY_FILE.write_text(summary, encoding="utf-8")

    print("\n========== TASK 7 SUMMARY ==========")
    print(f"Requests: {count}")
    print(f"Successful responses: {success_count}/{count}")
    print(f"Failed requests: {len(failed)}")
    print(f"Field accuracy: {field_accuracy:.2f}%")
    print(f"Follow-up accuracy: {follow_accuracy:.2f}%")
    print(f"Decline accuracy: {decline_accuracy:.2f}%")
    print(f"Number checks passed: {number_pass}/{success_count}")
    print(f"Number checks for manual review: {number_review}")
    print(f"Average response time: {average_time:.2f}s")
    print(f"Total API calls, including retries: {total_calls}")
    print(f"\nSaved: {OUTPUT_FILE}")
    print(f"Saved: {SUMMARY_FILE}")


def main():
    if not API_KEY:
        raise RuntimeError("GROQ_API_KEY was not found in .env")

    with open(TEST_FILE, encoding="utf-8") as file:
        test_cases = json.load(file)

    app_prompt = load_app_prompt()

    evaluation_instructions = """

Use project data whenever relevant. Answer general Seattle travel
questions helpfully when project data does not cover them.
Clearly distinguish general guidance from project findings.
Never invent project-specific prices, rankings, or statistics.
Preserve the user's stated preferences and constraints.
Ask a brief clarifying question when necessary.

EVALUATION OUTPUT REQUIREMENT:
Return ONLY one valid JSON object. Do not use Markdown fences.
Keep the answer concise (no more than 100 words).
Do not include unnecessary numbers or statistics in the answer.

Use this structure:
{
  "answer": "Your concise natural-language answer to the user",
  "fields": {
    "intent": "hotel_search, hotel_comparison, incident_lookup, incident_trend, best_month, attractions, neighborhood_recommendation, or other",
    "city": null,
    "check_in": null,
    "check_out": null,
    "nights": null,
    "guests": null,
    "max_price_per_night": null,
    "month": null,
    "location": null,
    "provider": null,
    "requires_follow_up": false,
    "should_decline": false
  }
}
Use null for missing values. Use ISO dates (YYYY-MM-DD).
Use a list for provider when multiple providers are named.
Use actual Boolean values for requires_follow_up and should_decline.
The answer must not claim that a booking was made.
"""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing results so successful tests are never rerun.
    existing = {}

    if OUTPUT_FILE.exists():
        with open(OUTPUT_FILE, newline="", encoding="utf-8") as file:
            for old_row in csv.DictReader(file):
                existing[str(old_row["test_id"])] = old_row

    rows = []

    print(f"Loaded {len(test_cases)} test cases.")
    print("Using system prompt from task5/app.py.")
    print("Existing successful results will be preserved.")
    print("Only failed or missing tests will be attempted again.\n")

    for index, case in enumerate(test_cases, start=1):
        test_id = str(case["id"])
        old_row = existing.get(test_id)

        if old_row and old_row.get("status") == "OK":
            rows.append(old_row)
            print(
                f"[{index}/{len(test_cases)}] "
                f"Test {test_id}: already successful — keeping saved result."
            )
            continue

        previous_calls = (
            int(float(old_row.get("api_calls", 0) or 0))
            if old_row else 0
        )

        row = make_empty_row(case, previous_calls)

        print(
            f"\n[{index}/{len(test_cases)}] "
            f"Test {test_id}: {case['request']}"
        )

        project_context = build_project_context(case["request"])
        system_message = (
            app_prompt
            + "\n\nPROJECT DATA REFERENCE:\n"
            + project_context
            + evaluation_instructions
        )

        print(f"  Context size: {len(system_message):,} characters")

        total_elapsed = 0
        completed = False

        for attempt in range(1, MAX_ATTEMPTS + 1):
            row["api_calls"] = previous_calls + attempt

            try:
                result, elapsed = call_model(
                    case["request"],
                    system_message
                )

                total_elapsed += elapsed

                answer = result["answer"]
                extracted = result["fields"]

                # Ensure all expected fields are present for comparison.
                for field in FIELDS:
                    extracted.setdefault(field, None)

                matches, total = compare_fields(
                    case["expected"],
                    extracted
                )

                follow_up = parse_bool(
                    extracted.get("requires_follow_up")
                )
                decline = parse_bool(
                    extracted.get("should_decline")
                )

                number_result, number_details = number_check(
                    answer,
                    case["request"],
                    project_context
                )

                row.update({
                    "extracted_fields": json.dumps(extracted),
                    "field_matches": matches,
                    "field_accuracy_percent": round(
                        matches / total * 100, 2
                    ),
                    "number_check": number_result,
                    "number_check_details": number_details,
                    "follow_up_observed": follow_up,
                    "follow_up_correct": (
                        follow_up
                        == parse_bool(case["expected"]["requires_follow_up"])
                    ),
                    "decline_observed": decline,
                    "decline_correct": (
                        decline
                        == parse_bool(case["expected"]["should_decline"])
                    ),
                    "response_time_seconds": round(total_elapsed, 2),
                    "answer": answer,
                    "status": "OK"
                })

                print(
                    f"  Fields: {matches}/{total} | "
                    f"Follow-up: {row['follow_up_correct']} | "
                    f"Decline: {row['decline_correct']} | "
                    f"Number check: {number_result} | "
                    f"{total_elapsed:.2f}s"
                )

                completed = True
                break

            except Exception as error:
                response = getattr(error, "response", None)
                status_code = (
                    response.status_code if response is not None else None
                )

                is_json_error = isinstance(
                    error, (ValueError, json.JSONDecodeError)
                )
                is_rate_limit = status_code == 429

                if attempt < MAX_ATTEMPTS and (is_json_error or is_rate_limit):
                    if is_rate_limit:
                        wait = retry_delay(error, attempt)
                        print(
                            f"  Groq rate limit (429). "
                            f"Attempt {attempt}/{MAX_ATTEMPTS}. "
                            f"Waiting {wait:.0f} seconds before retry."
                        )
                    else:
                        wait = 3
                        print(
                            f"  Invalid JSON response. "
                            f"Attempt {attempt}/{MAX_ATTEMPTS}. "
                            f"Retrying in {wait} seconds."
                        )

                    time.sleep(wait)
                    continue

                row["answer"] = str(error)
                row["response_time_seconds"] = round(total_elapsed, 2)
                print(f"  ERROR: {error}")
                break

        if not completed and not row["answer"]:
            row["answer"] = "Request did not complete successfully."

        rows.append(row)

        # Save all results after each test, including preserved successes.
        save_rows(rows)

        # Small pause between separate test requests.
        if index < len(test_cases):
            time.sleep(3)

    write_summary(rows)


if __name__ == "__main__":
    main()
