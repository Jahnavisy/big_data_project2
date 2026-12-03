# Task 7 — System Evaluation

## Test setup

- Test requests: 20
- Successful model responses: 20/20
- Failed requests: 0
- Model: `openai/gpt-oss-120b`
- System instructions: extracted from `task5/app.py`
- Project context: selected separately for each request from project CSV files
- API calls attempted, including retries: 31
- Average API calls per test request: 1.55
- Evaluation output: `results/t7_evaluation.csv`

## Results

| Measure | Result |
|---|---:|
| Successful responses | 20/20 (100.00%) |
| Extracted field matches | 202/240 (84.17%) |
| Follow-up decision accuracy | 95.00% (19/20) |
| Unsupported-city decline accuracy | 95.00% (19/20) |
| Number checks passed | 16/20 (80.00%) |
| Number checks requiring manual review | 4 |
| Average response time for successful requests | 1.42 seconds |
| Average API calls per request | 1.55 |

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

- No failed requests.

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
