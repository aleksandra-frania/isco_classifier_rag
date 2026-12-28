"""
Main script for ISCO classification using RAG with OpenAI API.
Fast, direct implementation matching the R version's performance.
"""
import os
from pathlib import Path
from openai import OpenAI
from document_stores import create_isco_store, create_glossary_store, load_isco_table
import pandas as pd

# Paths default to the repository folders, so the sample data works as-is.
# For your own data, set the environment variables ISCO_DATA_DIR, ISCO_INPUT_FILE etc. instead of editing the code.
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("ISCO_DATA_DIR", BASE_DIR / "data" / "raw"))
PROCESSED_DIR = Path(os.getenv("ISCO_PROCESSED_DIR", BASE_DIR / "data" / "processed"))
OUTPUT_DIR = Path(os.getenv("ISCO_OUTPUT_DIR", BASE_DIR / "output"))
PROMPTS_DIR = Path(os.getenv("ISCO_PROMPTS_DIR", BASE_DIR / "data" / "prompts"))

# Create directories if they don't exist
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Load system prompt
prompt_path = PROMPTS_DIR / "prompt.md"
with open(prompt_path, "r", encoding="utf-8") as f:
    system_prompt = f.read()

# Create or connect to stores
isco_store_path = str(PROCESSED_DIR / "openai_isco.db")
glossary_store_path = str(PROCESSED_DIR / "openai_glossary.db")

print("Initializing stores...")
isco_store = create_isco_store(isco_store_path, client, data_dir=DATA_DIR)
glossary_store = create_glossary_store(glossary_store_path, client, data_dir=DATA_DIR)
print("Stores ready!\n")
isco_df = load_isco_table(DATA_DIR)

# Define tools for OpenAI function calling
tools = [
    {
        "type": "function",
        "name": "rag_retrieve_isco_excerpts",
        "description": (
            "Use this tool to retrieve the most relevant excerpts from the ISCO "
            "knowledge store for a given text input. This function uses "
            "vector (semantic) similarity search."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The text to search for in the ISCO knowledge base"
                }
            },
            "required": ["text"],
            "additionalProperties": False
        }
    },
    {
        "type": "function",
        "name": "rag_retrieve_glossary_excerpts",
        "description": (
            "Use this tool to retrieve glossary entries for a given text input. "
            "This function uses vector (semantic) similarity search."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The text to search for in the glossary"
                }
            },
            "required": ["text"],
            "additionalProperties": False
        }
    }
]


if __name__ == "__main__":
    from functions import (parallel_chat, prepare_inputs, results_to_df, build_full_results,
                           load_progress, save_progress, check_price)
    from company_lookup import run_company_lookups
    import hashlib
    import json
    import time

    model = "gpt-6-luna"
    check_price(model)
    input_file = DATA_DIR / os.getenv("ISCO_INPUT_FILE", "inputs.csv")
    if not input_file.exists():
        raise SystemExit(f"No input file found at {input_file}")

    # Read everything exactly as written: keep blank lines, and keep answers such as "NA" as text
    print(f"Loading input data from {input_file}...")
    inputs_df = pd.read_csv(input_file, dtype=str, keep_default_na=False, skip_blank_lines=False)

    missing = {"job", "description"} - set(inputs_df.columns)
    if missing:
        raise SystemExit(f"Missing column(s) {sorted(missing)}. Found: {list(inputs_df.columns)}")

    # Results are named after the input file and the start time, so no run overwrites another
    run_name = f"{input_file.stem}_{time.strftime('%Y-%m-%d_%H-%M-%S')}"

    # Mark empty and duplicate rows, and save the list of removed rows
    prepared_df = prepare_inputs(inputs_df)
    to_classify = prepared_df[prepared_df["row_status"] == "classified"]
    removed_df = prepared_df[prepared_df["row_status"] != "classified"]

    removed_file = OUTPUT_DIR / f"{run_name}_removed.csv"
    removed_df.to_csv(removed_file, index=False)

    n_empty = (prepared_df["row_status"] == "empty").sum()
    n_duplicates = (prepared_df["row_status"] == "duplicate").sum()
    print(f"\nInput rows: {len(prepared_df)}")
    print(f"Removed: {n_empty} empty, {n_duplicates} duplicate(s)")
    print(f"Classifying {len(to_classify)} unique job descriptions in parallel...")

    # Classify the remaining rows. Every result is saved as soon as it is finished, so a run
    # that stops early can be continued by starting the script again.
    progress_file = OUTPUT_DIR / f"{input_file.stem}_progress.jsonl"

    # Saved results are only reused if model, prompt, tools and reference data are the same
    settings = [model, system_prompt, tools,
                isco_store.collection.metadata, glossary_store.collection.metadata]
    run_id = hashlib.sha256(json.dumps(settings, sort_keys=True).encode("utf-8")).hexdigest()

    texts = to_classify["job_description"].tolist()
    keys = [text.casefold() for text in texts]
    saved = load_progress(progress_file, run_id)
    todo = [(key, text) for key, text in zip(keys, texts) if key not in saved]
    if len(todo) < len(texts):
        print(f"Continuing an earlier run: {len(texts) - len(todo)} already done, {len(todo)} to go")

    def on_result(idx, result):
        key = todo[idx][0]
        saved[key] = result.to_dict()
        save_progress(progress_file, run_id, key, saved[key])

    start_time = time.time()
    parallel_chat(
        [text for _, text in todo],
        client,
        system_prompt,
        tools,
        isco_store,
        glossary_store,
        max_workers=50,
        model=model,
        isco_df=isco_df,
        on_result=on_result
    )
    # Look up unknown companies (glossary first, then the web) for broad codes and 9999
    def on_lookup_result(key, result):
        saved[key] = result
        save_progress(progress_file, run_id, key, result)

    lookup_file = OUTPUT_DIR / "company_lookups.csv"
    lookup_summary = run_company_lookups(
        dict(zip(keys, texts)), saved, on_lookup_result, lookup_file, client, system_prompt,
        tools, isco_store, glossary_store, model, isco_df
    )
    
    elapsed_time = time.time() - start_time
    results = [saved.get(key) for key in keys]  # None = failed
    n_failed = sum(r is None for r in results)
    results_df = results_to_df(results, to_classify["input_row"])

    # File with the classified rows only
    classified_df = to_classify.drop(columns=["row_status", "duplicate_of_row"]).merge(
        results_df, left_on="input_row", right_index=True, how="left", validate="one_to_one"
    )
    classified_file = OUTPUT_DIR / f"{run_name}_classified.csv"
    classified_df.to_csv(classified_file, index=False, float_format="%.10f")

    # File with all input rows, in the original order
    full_df = build_full_results(prepared_df, results_df)
    if len(full_df) != len(inputs_df):
        raise RuntimeError("The full results do not have the same number of rows as the input")
    full_file = OUTPUT_DIR / f"{run_name}_full.csv"
    full_df.to_csv(full_file, index=False, float_format="%.10f")

    # Summary
    total_cost = results_df["cost"].sum()
    print(f"\n{'='*60}")
    print("PROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"Total time: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
    print(f"Classified: {len(results_df) - n_failed}")
    print(f"Failed queries: {n_failed}")
    print(f"Total cost: ${total_cost:.10f}")
    if len(results_df) > 0:
        print(f"Average cost per query: ${total_cost/len(results_df):.10f}")
    print(f"Web search cost (not in the total above): ${lookup_summary['web_cost']:.4f}")
    print(f"Rows that need more information: {(full_df['needs_information'] == 'yes').sum()}")
    print("\nFiles saved:")
    print(f"  Classified rows only: {classified_file}")
    print(f"  Removed rows:         {removed_file}")
    print(f"  All input rows:       {full_file}")
    

    # The final files are saved: the progress file is only still needed to retry failed rows
    n_retry = n_failed + lookup_summary["n_unchecked"]
    if n_retry > 0:
        print(f"\n{n_retry} row(s) failed or could not be checked. Run the script again to retry only those.")
    else:
        progress_file.unlink(missing_ok=True)