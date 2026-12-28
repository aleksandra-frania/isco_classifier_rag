"""
Second step after the classification: look up companies that nobody knows.

Only rows with a broad code (ending in 0) or 9999 are checked. The order is always:
glossary first, then companies looked up earlier, and only then a web search.
The classification prompt (prompt.md) is not changed by this step.
"""
import csv
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, List

from openai import APITimeoutError

from functions import calculate_cost, get_isco

# Rows with a lower seriousness are only looked up if they combine a position with a possible
# company name, such as 'Chef, Paiperleck'. If no company is found, they stay as they are.
MIN_SERIOUS = 75

# Limits for one web search
SEARCH_TIMEOUT = 60       # seconds
MAX_WEB_ACTIONS = 2       # searches or opened pages per company
WEB_ACTION_PRICE = 0.01   # USD, see https://developers.openai.com/api/docs/pricing
BLOCKED_DOMAINS = ["facebook.com", "instagram.com", "tiktok.com", "x.com", "twitter.com",
                   "reddit.com", "youtube.com", "pinterest.com"]

LOOKUP_COLUMNS = ["company", "found", "information", "sources", "cost", "date"]

CHECK_PROMPT = """A high school student in Luxembourg described a parent's job. Answer five questions about the text.
You also get the ISCO-08 code it received so far, and excerpts from our glossary.

"company": the name of the specific company or institution mentioned in the text, as written there, without
any information about the person. Empty if there is none. General words such as 'factory', 'bank',
'hospital' or 'office' are not names. Many companies are named after ordinary words, animals, places or
families. So if the text combines a position with a word that is not part of the job title and makes no
sense otherwise, treat that word as a possible company name, even if it looks like a joke.

"describes_job": true if the text says anything about the person's job, tasks or position. False if it
contains only the name of a company.

"names_position": true if the text contains a real job title or position, in any language and even if
misspelled, such as 'Chef', 'Direktesch' or 'technicien'. False for insults, fictional characters,
'I don't know' or 'nothing'.

"glossary_term": the term of the glossary excerpt that describes this company, copied exactly. The name in
the text may be misspelled. Empty if no excerpt describes it. Do not use your own knowledge here.

"industry_matters": true if knowing what the company produces or does could lead to a more precise or a
different ISCO code. For example, a machine operator has a different code in a glass, plastics or food
factory, and a manager or boss has a different code in construction, health or aged care. False if the
job is the same in any company, such as a secretary, a cleaner or a driver."""

CHECK_FORMAT = {
    "format": {
        "type": "json_schema",
        "name": "company_check",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "company": {"type": "string"},
                "describes_job": {"type": "boolean"},
                "names_position": {"type": "boolean"},
                "glossary_term": {"type": "string"},
                "industry_matters": {"type": "boolean"}
            },
            "required": ["company", "describes_job", "names_position", "glossary_term", "industry_matters"],
            "additionalProperties": False
        }
    }
}

SEARCH_PROMPT = """Find out what a company or institution does. It is probably located in Luxembourg or nearby
in Belgium, France or Germany. The name was written by a student and may be misspelled.

First read the glossary excerpts. If one of them describes this company, use it and do not search the web.
Otherwise search the web. Use the company's own website, business directories or news, no social media or blogs.

Answer in English with one or two sentences: what the company produces or which services it offers.
Do not mention individual people. If you find nothing reliable, or if it is unclear which company is
meant, answer only: NOT FOUND"""


def _usage(response, model: str) -> Dict[str, Any]:
    """Token counts and cost of one response."""
    usage = response.usage
    cached = usage.input_tokens_details.cached_tokens or 0 if usage.input_tokens_details else 0
    tokens = {"prompt_tokens": usage.input_tokens, "completion_tokens": usage.output_tokens,
              "prompt_tokens_details": {"cached_tokens": cached}}
    return {"total_input": usage.input_tokens, "total_output": usage.output_tokens,
            "total_cached_input": cached, "cost": calculate_cost(tokens, model)}


def _add_usage(result: Dict[str, Any], usage: Dict[str, Any]):
    """Add time, tokens and cost to a result."""
    for key in ("total_input", "total_output", "total_cached_input", "cost", "elapsed_seconds"):
        result[key] = (result.get(key) or 0) + (usage.get(key) or 0)


def _remove_links(text: str) -> str:
    """Remove links such as ([site.lu](https://site.lu)) from a text. They are saved under sources."""
    return re.sub(r"\s*\(?\[[^\]]*\]\(https?://[^)\s]*\)\)?", "", text).strip()


def _format_excerpts(excerpts: List[Dict[str, Any]]) -> str:
    return "\n\n".join(e["text"] for e in excerpts) or "none"


def is_candidate(result: Dict[str, Any]) -> bool:
    """Only answers with a broad code (ending in 0) or 9999 can gain from a lookup."""
    code = str(result["isco"])
    return code == "9999" or code.endswith("0")


def is_serious(result: Dict[str, Any]) -> bool:
    return result["pct_serious"] >= MIN_SERIOUS


def check_company(text: str, result: Dict[str, Any], client, glossary_store, model: str) -> Dict[str, Any]:
    """
    Decide whether the company in a text should be looked up.
    Returns its name ('' = no lookup), what the glossary says about it ('' = nothing) and the usage.
    """
    start = time.time()
    excerpts = glossary_store.find_terms(text)
    known = {e["context"] for e in excerpts}
    excerpts += [e for e in glossary_store.search(text, top_k=5) if e["context"] not in known]
    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": CHECK_PROMPT},
            {"role": "user", "content": (
                f"Text: {text}\n"
                f"ISCO code: {result['isco']} ({result['isco_title']})\n\n"
                f"Glossary excerpts:\n{_format_excerpts(excerpts)}"
            )}
        ],
        text=CHECK_FORMAT,
        reasoning={"effort": "low"},
        store=False
    )
    answer = json.loads(response.output_text)

    # The model only answers the questions. The decision is made here.
    company = " ".join(answer["company"].split())
    if not (company and answer["describes_job"] and answer["industry_matters"]):
        company = ""
    if not is_serious(result) and not answer["names_position"]:
        company = ""

    glossary = {e["context"].strip().casefold(): e["text"] for e in excerpts}
    return {
        "company": company,
        "glossary_text": glossary.get(answer["glossary_term"].strip().casefold(), ""),
        "usage": {**_usage(response, model), "elapsed_seconds": time.time() - start}
    }


def search_company(company: str, client, glossary_store, model: str) -> Dict[str, Any]:
    """Find out what a company does. Only its name is sent, never the student's text."""
    excerpts = glossary_store.search(company, top_k=3)
    for excerpt in excerpts:
        if excerpt["context"].strip().casefold() == company.casefold():
            return {"company": company, "found": "glossary", "information": excerpt["text"],
                    "sources": "glossary", "cost": 0.0, "date": date.today().isoformat()}

    # No automatic retries, because every attempt can cost money
    try:
        response = client.with_options(timeout=SEARCH_TIMEOUT, max_retries=0).responses.create(
            model=model,
            input=[
                {"role": "system", "content": SEARCH_PROMPT},
                {"role": "user", "content": (
                    f"Company: {company}\n\nGlossary excerpts:\n{_format_excerpts(excerpts)}"
                )}
            ],
            tools=[{
                "type": "web_search",
                "search_context_size": "low",
                "filters": {"blocked_domains": BLOCKED_DOMAINS},
                "user_location": {"type": "approximate", "country": "LU"}
            }],
            max_tool_calls=MAX_WEB_ACTIONS,
            reasoning={"effort": "low"},
            store=False
        )
    except APITimeoutError:
        return {"company": company, "found": "no", "information": "none",
                "sources": "time limit reached", "cost": 0.0, "date": date.today().isoformat()}

    n_web = sum(item.type == "web_search_call" for item in response.output)
    sources = [
        annotation.url
        for item in response.output if item.type == "message"
        for part in item.content if part.type == "output_text"
        for annotation in part.annotations if annotation.type == "url_citation"
    ]
    information = _remove_links(" ".join(response.output_text.split()))
    is_found = bool(information) and "NOT FOUND" not in information.upper()
    return {
        "company": company,
        "found": ("web" if n_web > 0 else "glossary") if is_found else "no",
        "information": information if is_found else "none",
        "sources": "; ".join(dict.fromkeys(sources)) or "none",
        "cost": _usage(response, model)["cost"] + n_web * WEB_ACTION_PRICE,
        "date": date.today().isoformat()
    }


def load_lookups(lookup_file: Path) -> Dict[str, Dict[str, Any]]:
    """Companies looked up earlier, so that no company is paid for twice."""
    if not lookup_file.exists():
        return {}
    with open(lookup_file, encoding="utf-8-sig", newline="") as f:
        return {row["company"].casefold(): row for row in csv.DictReader(f)}


def save_lookup(lookup_file: Path, lookup: Dict[str, Any]):
    """Add one company to the lookup file."""
    is_new = not lookup_file.exists()
    with open(lookup_file, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOOKUP_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(lookup)


def _run_parallel(function: Callable, items: List, on_done: Callable, max_workers: int):
    """Run function(item) in parallel, and on_done(item, value) here after each one."""
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(function, item): item for item in items}
        try:
            for future in as_completed(futures):
                try:
                    value = future.result()
                except Exception as e:
                    print(f"Error in company lookup: {e}")
                    continue
                on_done(futures[future], value)
        except BaseException:
            executor.shutdown(wait=False, cancel_futures=True)
            raise


def run_company_lookups(texts: Dict[str, str], results: Dict[str, Dict[str, Any]], on_result: Callable,
                        lookup_file: Path, client, system_prompt: str, tools: List[Dict],
                        isco_store, glossary_store, model: str, isco_df, max_workers: int = 50) -> Dict:
    """
    Improve broad codes by looking up unknown companies.

    texts and results are {key: job description} and {key: result}. on_result(key, result) is called
    for each finished row. Returns a summary. Rows with an error are marked 'not checked'.
    """
    todo = [key for key in texts if key in results and "needs_information" not in results[key]]

    def finish(key, result, company="none", information="none", needs_information="no", before="none"):
        on_result(key, {**result, "company": company, "company_info": information,
                        "needs_information": needs_information, "isco_before_lookup": before})

    # 1. Which rows need a lookup, and for which company?
    candidates = []
    for key in todo:
        if is_candidate(results[key]):
            candidates.append(key)
        else:
            finish(key, results[key])

    rows_by_company, names, checked, from_glossary = {}, {}, {}, {}

    def on_checked(key, check):
        company = check["company"]
        checked[key] = dict(results[key])
        _add_usage(checked[key], check["usage"])
        if not company:
            finish(key, checked[key])
            return
        rows_by_company.setdefault(company.casefold(), []).append(key)
        names.setdefault(company.casefold(), company)
        if check["glossary_text"]:
            from_glossary[company.casefold()] = {
                "company": company, "found": "glossary", "information": check["glossary_text"]
            }

    _run_parallel(lambda key: check_company(texts[key], results[key], client, glossary_store, model),
                  candidates, on_checked, max_workers)

    # 2. Look up each company once. The glossary always comes first, then earlier lookups.
    lookups = {**load_lookups(lookup_file), **from_glossary}
    new = [company for company in rows_by_company if company not in lookups]
    if rows_by_company:
        print(f"Companies that matter for the code: {len(rows_by_company)}, not yet known: {len(new)}")
    web_cost = 0.0

    def on_searched(company, lookup):
        nonlocal web_cost
        web_cost += lookup["cost"]
        lookups[company] = lookup
        if lookup["found"] != "glossary":
            save_lookup(lookup_file, lookup)

    _run_parallel(lambda company: search_company(names[company], client, glossary_store, model),
                  new, on_searched, max_workers)

    # 3. Classify the rows again with the information that was found
    to_classify = []
    for company, keys in rows_by_company.items():
        lookup = lookups.get(company)
        for key in keys:
            if lookup is None:
                continue  # error: not saved, so that the next run tries again
            if lookup["found"] == "glossary":
                tool = "rag_retrieve_glossary_excerpts"
            else:
                tool = "web_search" if company in new else "web_search (saved)"
            used = [t for t in checked[key]["tools_used"].split("; ") if t != "none"]
            checked[key]["tools_used"] = "; ".join(dict.fromkeys(used + [tool]))
            if lookup["found"] == "no":
                # A non-serious answer without a real company is simply nonsense
                needs_information = "yes" if is_serious(checked[key]) else "no"
                finish(key, checked[key], company=names[company], needs_information=needs_information)
            else:
                to_classify.append((key, company))

    def classify_again(item):
        key, company = item
        text = (
            f"{texts[key]}\n\n"
            f"[Additional information, not written by the student. "
            f"{names[company]}: {_remove_links(lookups[company]['information'])}\n"
            f"Without this information, the code was {checked[key]['isco']} ({checked[key]['isco_title']}). "
            "Use the information to choose the most precise ISCO code that is certain. If the company makes "
            "different products that would lead to different codes, choose the most precise group that "
            "covers all of them (a code ending in 0). Do not choose a group called 'not elsewhere "
            "classified' only because details are missing. "
            "Say in the explanation how you used this information.]"
        )
        return get_isco(text, client, system_prompt, tools, isco_store, glossary_store,
                        model, isco_df).to_dict()

    def on_classified(item, new_result):
        key, company = item
        old = checked[key]
        # The new code always counts, whether it is more precise, broader or in another major group.
        # Only 'not classifiable' or a code that does not exist never replaces the first code.
        is_unusable = new_result["isco"] == "9999" or new_result["isco_title"] is None
        best = dict(old if is_unusable else new_result)
        for name in ("total_input", "total_output", "total_cached_input", "cost", "elapsed_seconds"):
            best[name] = (old.get(name) or 0) + (new_result.get(name) or 0)
        used = old["tools_used"].split("; ") + new_result["tools_used"].split("; ")
        best["tools_used"] = "; ".join(dict.fromkeys(t for t in used if t != "none"))
        finish(key, best, company=names[company], information=_remove_links(lookups[company]["information"]),
               before=old["isco"])

    _run_parallel(classify_again, to_classify, on_classified, max_workers)

    # Rows with an error keep their first result. They are not saved as finished.
    n_unchecked = 0
    for key in todo:
        if "needs_information" not in results[key]:
            n_unchecked += 1
            results[key] = {**results[key], "company": "none", "company_info": "none",
                            "needs_information": "not checked", "isco_before_lookup": "none"}
    return {"web_cost": web_cost, "n_unchecked": n_unchecked}