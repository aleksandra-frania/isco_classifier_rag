# ISCO Classification with RAG + OpenAI API

This project implements an **ISCO-08 job classification pipeline** using:

- 🔎 **RAG (Retrieval-Augmented Generation)** with ChromaDB  
- 🧠 **OpenAI GPT models** (`gpt-6-luna`, via the Responses API)  
- 📚 Semantic vector search (embeddings with `text-embedding-3-small`, cosine similarity)
- ⚡ Parallel batch processing  
- 🧹 Empty and duplicate rows are removed before classification and added back afterwards  
- 💾 Interrupted runs continue where they stopped  

It classifies short job descriptions (e.g. written by children about their parents) into official **ISCO-08 occupation codes**, and returns:

- ISCO code  
- ISCO title  
- ISEI value  
- Certainty percentage  
- Seriousness percentage  
- Explanation  
- Token usage + cost  
- Tool usage  

---

# 📁 Project Structure

```
isco_classifier_rag/
│
├── data/                 
│   ├── processed/            # created automatically (vector databases)
│   ├── prompts/
│   │   └── prompt.md
│   └── raw/
│       ├── glossary.csv
│       ├── inputs.csv                # ⚠️ fictional/sample data - not real
│       ├── ISCO-08 EN Structure and definitions.csv
│       ├── ISCO-08 Luxembourg.csv
│       ├── isco08_de_fr.csv
│       └── l1_schools_2025.csv
│
├── output/                   # created automatically (classification results)               
│
├── src/
│   └── isco_classifier/
│       ├── document_stores.py
│       ├── functions.py
│       ├── main.py
│       └── test.py
│
├── LICENSE
├── README.md
└── requirements.txt
```

> **Note:** `data/raw/inputs.csv` contains fictional example data for demonstration purposes only — it does not contain real job descriptions or respondent data.

---

# ⚙️ Paths

By default all paths are relative to the repository folder, so the example data works without any changes:

| Folder | Default | Environment variable |
|--------|---------|----------------------|
| Reference and input data | `data/raw/` | `ISCO_DATA_DIR` |
| Vector databases | `data/processed/` | `ISCO_PROCESSED_DIR` |
| Results | `output/` | `ISCO_OUTPUT_DIR` |
| Prompts | `data/prompts/` | `ISCO_PROMPTS_DIR` |

The folders `data/processed/` and `output/` are created automatically on the first run.

The input file defaults to `data/raw/inputs.csv`. Set `ISCO_INPUT_FILE` to use another file name (inside the data folder). The data folder must also contain the ISCO reference files.

To use your own data, set the variables before running, for example:

```bash
export ISCO_DATA_DIR="/path/to/my/data"
export ISCO_INPUT_FILE="my_inputs.csv"
```

---


# 🔐 Environment Setup

## 1️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

---

## 2️⃣ Set OpenAI API Key

### Mac / Linux
```bash
export OPENAI_API_KEY="your_api_key_here"
```

### Windows (PowerShell)
```powershell
setx OPENAI_API_KEY "your_api_key_here"
```

---

# 🧠 How It Works

## 1️⃣ RAG Stores

Two ChromaDB stores are created:

- `isco_collection`
- `glossary_collection`

They are stored inside:

```
PROCESSED_DIR/openai_isco.db
PROCESSED_DIR/openai_glossary.db
```

The first time you run the script, the reference files are loaded, combined and embedded using `text-embedding-3-small`:

- **ISCO store:** code, English title, German/French title, ISEI value, definition, tasks, included and excluded occupations, and notes for Luxembourg
- **Glossary store:** glossary terms and school abbreviations, each together with its explanation

Later runs reuse the stores. If the reference data changes, the affected store is **rebuilt automatically**. There is no need to delete anything.

---

## 2️⃣ Classification Flow

For each job description:

1. System prompt is loaded from:
   ```
   PROMPTS_DIR/prompt.md
   ```

2. Model can call tools:
   - `rag_retrieve_isco_excerpts`
   - `rag_retrieve_glossary_excerpts`

3. Retrieved excerpts are injected into the conversation

4. Model returns a structured first line:

```
ISCO_CODE, PCT_CERTAIN, PCT_SERIOUS
```

5. The system:
   - Looks up title + ISEI
   - Calculates token cost
   - Saves the result immediately

---

# 📄 Input File Format

The input CSV needs a header row with these two columns:

| Column | Description |
|--------|-------------|
| job | Job title as written by the respondent |
| description | Optional free-text description of the job (may be empty) |

Both columns are combined into one text per respondent before classification.
Other columns (such as an ID) are kept in the output, but are not sent to the model.
Everything is read exactly as written: completely blank lines count as empty rows, and answers such as "NA" are treated as text.
See `data/raw/inputs.csv` for a (fictional) example.

# 🚀 Running Batch Classification

```bash
python src/isco_classifier/main.py
```

The script will:

1. Stop if the model has no price in `PRICING`, or if the input file is missing
2. Set aside **empty rows** and **duplicates**, so that no tokens are spent on them. Two rows are duplicates if job and description are the same, ignoring upper/lower case and spaces at the start and end. The first one is classified.
3. Classify the remaining rows in parallel (`max_workers=50`)
4. Save three files and print a time and cost summary

## Output files

The files are named after the input file and the time of the run, so no run overwrites another:

| File | Contents |
|------|----------|
| `inputs_2026-12-22_11-44-23_classified.csv` | Only the rows that were sent to the model |
| `inputs_2026-12-22_11-44-23_removed.csv` | Empty and duplicate rows that were removed before classification |
| `inputs_2026-12-22_11-44-23_full.csv` | **All input rows in their original order**, with duplicates and empty rows added back |

Use the `_full` file for statistics about respondents.

## Interrupted runs and failed rows

Every result is saved to `OUTPUT_DIR/<input file>_progress.jsonl` as soon as it is finished. If a run stops early (crash, `Ctrl+C`), start the script again: it continues with the rows that are still missing. If some rows failed, starting it again retries only those.

The progress file is deleted once all rows have succeeded. Saved results are only reused if the model, prompt, tools and reference data are unchanged. Other changes in the code, such as the reasoning effort, are not detected: delete the progress file to start from the beginning.

---

# 🧪 Running a Single Test

```bash
python src/isco_classifier/test.py
```

Example test query:

```
"Prof op der uni"
```

You will see:

- ISCO Code
- Title
- ISEI
- Certainty
- Explanation
- Token usage
- Cost
- Searches made by the model

This makes a real (paid) API call.

---

# 💰 Cost Calculation

Pricing is defined inside `functions.py`:

```python
PRICING = {
    "gpt-6-luna": {
        "input": 0.10,
        "cached_input": 0.01,
        "output": 0.50
    }
}
```

Prices are in USD per 1M tokens. They are not updated automatically, so compare them with [OpenAI's pricing page](https://developers.openai.com/api/docs/pricing) before a large run.

The script stops before classifying anything if the model is not in this list. The cost of creating the embeddings is not included.

Each result stores:

- prompt tokens
- completion tokens
- cached tokens
- total cost (10 decimal precision)

---

# ⚡ Performance

The system is optimized for:

- High-throughput parallel processing
- Efficient RAG retrieval
- Minimal tool-call iterations (1–3 typical)

Parallelism controlled by:

```python
max_workers=50
```

Adjust depending on:
- API rate limits
- Server capacity
- Available CPU cores

---

# 🧩 Output Columns

The `_full` file contains all columns of the input file, plus:

| Column | Description |
|--------|-------------|
| input_row | Position in the input file (1 = first row below the header) |
| job_description | Job and description combined, as sent to the model |
| row_status | `classified`, `duplicate` or `empty` |
| duplicate_of_row | For duplicates: the `input_row` whose result was copied (otherwise 0) |
| isco | ISCO-08 code, `9999` = not classifiable |
| pct_certain | Model certainty |
| pct_serious | Model seriousness rating |
| isco_title | Official title |
| isei | ISEI value, 0 for code `9999` |
| explanation | Model reasoning |
| elapsed_seconds | Runtime per query |
| tools_used | Which search tools were used, or `none` |
| cost | USD cost |
| model | Model used |
| total_input | Input tokens |
| total_output | Output tokens |
| total_cached_input | Cached tokens |

The `_classified` file has the same columns, except `row_status` and `duplicate_of_row`. The `_removed` file has only the input columns and the first four columns of this table.

**Good to know when analysing the results:**

- **Empty rows** get code `9999`, certainty 100, seriousness 0 and ISEI 0. Leave them out (`row_status` = `empty`) when averaging certainty or seriousness.
- **ISEI 0** is not a real score. Leave these rows out when averaging ISEI.
- **Duplicates** have a copy of the result, but 0 for time, cost and tokens, so that totals are correct.
- **Failed rows** have `ERROR: classification failed` in `explanation` and no code. Their `row_status` is `classified`.
- Read `isco` as text, otherwise armed forces codes lose their leading zero (`0110`).

---

# 🛠 Customization

## Change model

In `main.py` (and in `test.py` for the single test):

```python
model = "gpt-6-luna"
```

Add the price of the new model to `PRICING` in `functions.py`. The model must support tools and reasoning in the Responses API.

OpenAI retires models regularly. If you get a 404 error saying that the model has been deprecated, choose a new one from the [deprecations page](https://developers.openai.com/api/docs/deprecations).

---

## Change reasoning effort

In `functions.py`:

```python
reasoning={"effort": "medium"}
```

Higher effort can improve difficult cases, but is slower and costs more.

---

## Change number of parallel workers

In `main.py`:

```python
max_workers=50
```

---

## Modify retrieval depth

In `functions.py`:

```python
results = isco_store.search(function_args['text'], top_k=7)
results = glossary_store.search(function_args['text'], top_k=3)
```

---

# 🧱 Important Notes

- All ISCO codes in the reference data have 4 digits. If Excel removes leading zeros when saving the file (`0110` becomes `110`), they are restored when the file is loaded
- Groups that share a code after padding (such as 112 and 1120) are reduced to the more specific one
- ISEI values are converted to nullable integers
- Empty job descriptions return code `9999`
- An error in one query does not stop the others. The error message is printed in the console
- The ISCO code returned by the model is not checked against the ISCO table
- Job descriptions are sent to the OpenAI API. Responses are requested with `store=False`
- The MIT license covers the code only. The ISCO-08 reference files in `data/raw/` come from the ILO and remain subject to their original terms.

---

# 📌 Summary

This project provides:

- Fully automated ISCO-08 classification
- RAG-powered retrieval
- Parallel processing
- Cost tracking
- Clean structured output
- Persistent vector storage that updates itself
- Results in the same order as the input

It is designed for **large-scale occupational classification tasks**.

---