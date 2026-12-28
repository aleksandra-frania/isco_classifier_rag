"""
Functions for ISCO classification and result processing using OpenAI direct API.
"""
import json
import re
import time
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import pandas as pd
from pathlib import Path


# OpenAI API Pricing for gpt-6-luna (USD per 1M tokens), see https://developers.openai.com/api/docs/pricing
PRICING = {
    "gpt-6-luna": {
        "input": 0.10,
        "cached_input": 0.01,
        "output": 0.50
    }
}

NOT_CLASSIFIABLE_TITLE = "Not classifiable"


def check_price(model: str):
    """Stop the program if the model has no price, before any money is spent."""
    if model not in PRICING:
        raise SystemExit(f"No price for '{model}' in PRICING (functions.py). Add it before running.")
    

def calculate_cost(tokens: Dict[str, int], model: str = "gpt-6-luna") -> float:
    """
    Calculate the cost of API usage based on token counts.
    
    Args:
        tokens: Dictionary with token counts
        model: Model name
    
    Returns:
        Cost in USD
    """
    
    pricing = PRICING[model]
    
    input_tokens = tokens.get('prompt_tokens', 0)
    output_tokens = tokens.get('completion_tokens', 0)
    cached_tokens = tokens.get('prompt_tokens_details', {}).get('cached_tokens', 0)
    
    # Calculate regular input tokens (total input - cached)
    regular_input_tokens = input_tokens - cached_tokens
    
    # Calculate cost (convert from per 1M to actual cost)
    input_cost = (regular_input_tokens / 1_000_000) * pricing['input']
    cached_cost = (cached_tokens / 1_000_000) * pricing['cached_input']
    output_cost = (output_tokens / 1_000_000) * pricing['output']
    
    total_cost = input_cost + cached_cost + output_cost
    
    return total_cost


@dataclass
class ISCOResult:
    """Result from ISCO classification."""
    isco: Optional[str]
    pct_certain: int
    pct_serious: int
    isco_title: Optional[str] = None
    isei: Optional[int] = None  # Changed to int
    explanation: Optional[str] = None
    elapsed_seconds: float = 0.0
    tools_used: List[Dict[str, Any]] = field(default_factory=list)
    tokens: Dict[str, int] = field(default_factory=dict)
    cost: float = 0.0
    model: str = "gpt-6-luna"
    
    def __str__(self):
        """String representation of the result."""
        lines = [
            f"ISCO Code: {self.isco or 'NA'}",
        ]
        
        if self.isco_title:
            lines.append(f"Title: {self.isco_title}")
        
        if self.isei is not None:
            lines.append(f"ISEI: {self.isei}")
        
        lines.append(f"Certainty: {self.pct_certain}% | Seriousness: {self.pct_serious}%")
        lines.append(f"Elapsed: {self.elapsed_seconds:.2f} seconds")
        
        if self.tokens:
            total_input = self.tokens.get('prompt_tokens', 0)
            total_output = self.tokens.get('completion_tokens', 0)
            total_cached = self.tokens.get('prompt_tokens_details', {}).get('cached_tokens', 0)
            
            token_str = f"Tokens: {total_input} in / {total_output} out"
            if total_cached > 0:
                token_str += f" ({total_cached} cached)"
            token_str += f" | Cost: ${self.cost:.10f}"
            lines.append(token_str)
        
        if self.explanation:
            lines.append(f"\nExplanation:\n{self.explanation}")
        
        if self.tools_used:
            lines.append(f"\nTools used: {len(self.tools_used)} call(s)")
            for tool in self.tools_used:
                tool_line = f"  - {tool['name']}"
                if 'arguments' in tool and 'text' in tool['arguments']:
                    tool_line += f" ('{tool['arguments']['text']}')"
                lines.append(tool_line)
        
        return "\n".join(lines)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for DataFrame creation."""
        result = {
            'isco': self.isco,
            'pct_certain': self.pct_certain,
            'pct_serious': self.pct_serious,
            'isco_title': self.isco_title,
            'isei': self.isei,
            'explanation': self.explanation,
            'elapsed_seconds': self.elapsed_seconds,
            'tools_used': "; ".join(dict.fromkeys(t['name'] for t in self.tools_used)) or "none",
            'cost': round(self.cost, 10),  # Round to 10 decimal places for storage
            'model': self.model
        }
        
        # Add token information
        if self.tokens:
            result['total_input'] = self.tokens.get('prompt_tokens', 0)
            result['total_output'] = self.tokens.get('completion_tokens', 0)
            result['total_cached_input'] = self.tokens.get('prompt_tokens_details', {}).get('cached_tokens', 0)
        else:
            result['total_input'] = None
            result['total_output'] = None
            result['total_cached_input'] = None
        
        return result


def handle_tool_calls(client, messages, tools, isco_store, glossary_store, 
                     model="gpt-6-luna", max_iterations=5):
    """
    Handle tool calls in a loop until completion.
    Optimized for speed - typically completes in 1-3 iterations.
    """
    tools_used = []
    total_tokens = {}
    
    for iteration in range(max_iterations + 1):
        # After max_iterations rounds of searching, force a final answer from what was retrieved
        tool_choice = "auto" if iteration < max_iterations else "none"
        response = client.responses.create(
            model=model,
            input=messages,
            tools=tools,
            tool_choice=tool_choice,
            reasoning={"effort": "medium"},
            store=False,
            include=["reasoning.encrypted_content"]
        )
        
        # Accumulate token usage
        if response.usage:
            usage = response.usage
            details = usage.input_tokens_details
            cached = (details.cached_tokens or 0) if details else 0
            total_tokens['prompt_tokens'] = total_tokens.get('prompt_tokens', 0) + usage.input_tokens
            total_tokens['completion_tokens'] = total_tokens.get('completion_tokens', 0) + usage.output_tokens
            total_tokens['total_tokens'] = total_tokens.get('total_tokens', 0) + usage.total_tokens
            token_details = total_tokens.setdefault('prompt_tokens_details', {'cached_tokens': 0})
            token_details['cached_tokens'] += cached

        # Check if there are tool calls
        tool_calls = [item for item in response.output if item.type == "function_call"]
        if not tool_calls:
            messages.append({"role": "assistant", "content": response.output_text})
            return messages, tools_used, total_tokens

        # Keep the model's reasoning and tool calls for the next round
        messages.extend(response.output)
        
        # Process each tool call
        for tool_call in tool_calls:
            function_name = tool_call.name
            function_args = json.loads(tool_call.arguments)
            
            # Record tool usage
            tools_used.append({
                'id': tool_call.call_id,
                'name': function_name,
                'arguments': function_args
            })
            
            # Execute the appropriate tool (fast retrieval)
            if function_name == "rag_retrieve_isco_excerpts":
                results = isco_store.search(function_args['text'], top_k=7)
            elif function_name == "rag_retrieve_glossary_excerpts":
                # Terms that are literally in the student's text come first, then similar entries
                student_text = messages[1]["content"].split("\n\n[Additional information")[0]
                results = glossary_store.find_terms(student_text)
                known = {r['context'] for r in results}
                results += [r for r in glossary_store.search(function_args['text'], top_k=3)
                            if r['context'] not in known]
            else:
                results = []
            
            # Format results as text (compact format for speed)
            result_text = "\n\n".join([
                f"Context: {r['context']}\n{r['text']}" 
                for r in results
            ])
            
            # Add tool result to messages
            messages.append({
                "type": "function_call_output",
                "call_id": tool_call.call_id,
                "output": result_text or "No results found."
            })
    
    return messages, tools_used, total_tokens


def parse_percentage(value: str) -> int:
    """Convert '85', '85%' or ' 85 % ' to the integer 85."""
    match = re.search(r"\d+", value)
    if match is None:
        raise ValueError(f"No number found in {value!r}")
    return int(match.group())


def process_isco_result(messages: List[Dict], tools_used: List[Dict], 
                       tokens: Dict, elapsed: float, model: str,
                       isco_df: pd.DataFrame = None) -> ISCOResult:
    """Process the final response into an ISCOResult object."""
    # Get the last assistant message
    response_text = ""
    for msg in reversed(messages):
        # If it's a ChatCompletionMessage object
        if hasattr(msg, "role") and hasattr(msg, "content"):
            if msg.role == "assistant" and msg.content:
                response_text = msg.content
                break
        # If it's a dictionary
        elif isinstance(msg, dict):
            if msg.get("role") == "assistant" and isinstance(msg.get("content"), str):
                response_text = msg["content"]
                break
    
    # Parse the response
    lines = response_text.strip().split('\n')
    first_line = lines[0].strip()
    
    # Extract comma-separated values
    values = [v.strip() for v in first_line.split(',')]
    
    # Calculate cost first so it's available for all return paths
    cost = calculate_cost(tokens, model)
    
    if len(values) < 3:
        return ISCOResult(
            isco=None,
            pct_certain=0,
            pct_serious=0,
            explanation=f"Unexpected format: {response_text[:200]}",
            elapsed_seconds=elapsed,
            tools_used=tools_used,
            tokens=tokens,
            cost=cost,
            model=model
        )
    
    try:
        isco_code = None if values[0] == "NA" else values[0]
        pct_certain = parse_percentage(values[1])
        pct_serious = parse_percentage(values[2])
    except (ValueError, IndexError) as e:
        return ISCOResult(
            isco=None,
            pct_certain=0,
            pct_serious=0,
            explanation=f"Parse error: {e}",
            elapsed_seconds=elapsed,
            tools_used=tools_used,
            tokens=tokens,
            cost=cost,
            model=model
        )
    
    # Extract explanation (everything after first line)
    explanation = '\n'.join(line.strip() for line in lines[1:] if line.strip())
    
    # Get ISCO info if code is valid
    isco_title = None
    isei = None
    
    if isco_code and isco_df is not None:
        matching_rows = isco_df[isco_df['ISCO 08 Code'] == str(isco_code).strip()]
        if not matching_rows.empty:
            row = matching_rows.iloc[0]
            isco_title = row.get('Title EN')
            raw_isei = row.get('ISEI value')
            if pd.notna(raw_isei):
                isei = int(raw_isei)

                
    if not isco_code or isco_code == "9999":
        isco_code = "9999"
        isco_title = NOT_CLASSIFIABLE_TITLE
        isei = 0
        if not explanation:
            explanation = "Unclassifiable job description."
    
    return ISCOResult(
        isco=isco_code,
        pct_certain=pct_certain,
        pct_serious=pct_serious,
        isco_title=isco_title,
        isei=isei,
        explanation=explanation if explanation else None,
        elapsed_seconds=elapsed,
        tools_used=tools_used,
        tokens=tokens,
        cost=cost,
        model=model
    )



def get_isco(query: str, client, system_prompt: str, tools: List[Dict],
             isco_store, glossary_store, model: str = "gpt-6-luna", 
             isco_df: pd.DataFrame = None) -> ISCOResult:
    """
    Classify a job description using the ISCO classification system.
    Fast implementation targeting ~6 seconds per query like R version.
    
    Args:
        query: Job description to classify
        client: OpenAI client
        system_prompt: System prompt for the model
        tools: Tool definitions for RAG
        isco_store: ISCO document store
        glossary_store: Glossary document store
        model: Model to use for classification
        isco_df: Optional ISCO DataFrame for lookups (will load if not provided)
    
    Returns:
        ISCOResult object with classification details
    """
    start_time = time.time()
    
    if query is None or not query.strip():
        elapsed = time.time() - start_time
        return ISCOResult(
            isco="9999",
            pct_certain=100,
            pct_serious=0,
            isco_title=NOT_CLASSIFIABLE_TITLE,
            explanation="Empty job and description fields.",
            elapsed_seconds=elapsed,
            tools_used=[],
            tokens={},
            cost=0.0,
            model=model
        )
    
    # Initialize messages
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query}
    ]
    
    # Handle tool calls (typically 1-3 iterations)
    messages, tools_used, tokens = handle_tool_calls(
        client, messages, tools, isco_store, glossary_store, model
    )
    
    elapsed = time.time() - start_time
    
    return process_isco_result(messages, tools_used, tokens, elapsed, model, isco_df)


def parallel_chat(queries: List[str], client, system_prompt: str, tools: List[Dict],
                 isco_store, glossary_store, max_workers: int = 20,
                 model: str = "gpt-6-luna", isco_df: pd.DataFrame = None,
                 on_result=None) -> List[ISCOResult]:
    """
    Process multiple queries in parallel for maximum speed.
    
    Args:
        queries: List of job descriptions to classify
        client: OpenAI client
        system_prompt: System prompt for the model
        tools: Tool definitions for RAG
        isco_store: ISCO document store
        glossary_store: Glossary document store
        max_workers: Maximum number of parallel workers
        model: Model to use for classification
        isco_df: Optional ISCO DataFrame for lookups (will load once if not provided)
    
    Returns:
        List of ISCOResult objects
    """
    if isco_df is None:
        raise ValueError("isco_df is required: load it with document_stores.load_isco_table(DATA_DIR)")

    
    results = [None] * len(queries)
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_idx = {
            executor.submit(
                get_isco, query, client, system_prompt, tools,
                isco_store, glossary_store, model, isco_df
            ): idx
            for idx, query in enumerate(queries)
        }
        
        # Collect results as they complete
        try:
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    print(f"Error processing query {idx}: {e}")
                    continue
                if on_result is not None:
                    on_result(idx, results[idx])
        except BaseException:
            # Stopped (for example with Ctrl+C): do not start the queries that are still waiting
            executor.shutdown(wait=False, cancel_futures=True)
            raise
    
    return results


def isco_diff_position(code1: Optional[str], code2: Optional[str]) -> Optional[int]:
    """
    Find the first position where two ISCO codes differ.
    
    Args:
        code1: First ISCO code
        code2: Second ISCO code
    
    Returns:
        Position of first difference (1-indexed), or 0 if identical, or None if either is NA
    """
    if code1 is None or code2 is None:
        return None
    
    if code1 == code2:
        return 0
    
    # Find first differing position
    for i, (c1, c2) in enumerate(zip(code1, code2), start=1):
        if c1 != c2:
            return i
    
    # One is a prefix of the other
    return min(len(code1), len(code2)) + 1



# Columns of the classification results, in output order
RESULT_COLUMNS = [
    "isco", "pct_certain", "pct_serious", "isco_title", "isei", "explanation",
    "company", "company_info", "needs_information", "isco_before_lookup",
    "elapsed_seconds", "tools_used", "cost", "model",
    "total_input", "total_output", "total_cached_input"
]
INTEGER_COLUMNS = ["pct_certain", "pct_serious", "isei",
                   "total_input", "total_output", "total_cached_input"]
USAGE_COLUMNS = ["elapsed_seconds", "tools_used", "cost",
                 "total_input", "total_output", "total_cached_input"]


def prepare_inputs(inputs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Number every input row and mark which ones need to be classified.

    Adds these columns (no row is removed here):
        input_row: position in the input file (1 = first row below the header)
        job_description: job and description combined, as sent to the model
        row_status: 'classified', 'duplicate' or 'empty'
        duplicate_of_row: for duplicates, the input_row that is classified instead
    """
    df = inputs_df.fillna("").reset_index(drop=True)
    df.insert(0, "input_row", range(1, len(df) + 1))
    df["job_description"] = (
        df["job"].str.strip() + " " + df["description"].str.strip()
    ).str.strip()

    is_empty = df["job_description"] == ""

    # Compare without case sensitivity: "Dentiste", "dentiste" and "DENTISTE" are the same
    comparison_key = df["job_description"].str.casefold()
    is_duplicate = ~is_empty & comparison_key.duplicated(keep="first")

    df["row_status"] = "classified"
    df.loc[is_empty, "row_status"] = "empty"
    df.loc[is_duplicate, "row_status"] = "duplicate"

    # 0 means that the row is not a duplicate
    first_row = df.groupby(comparison_key)["input_row"].transform("first")
    df["duplicate_of_row"] = first_row.where(is_duplicate, 0)
    return df


def results_to_df(results: List[Optional[Dict[str, Any]]], input_rows) -> pd.DataFrame:
    """Convert results to a DataFrame indexed by input_row (failed queries keep their row)."""
    data = [
        r if r is not None else {"explanation": "ERROR: classification failed"}
        for r in results
    ]
    df = pd.DataFrame(data, index=pd.Index(input_rows, name="input_row"), columns=RESULT_COLUMNS)
    return df.astype({col: "Int64" for col in INTEGER_COLUMNS})


def build_full_results(prepared_df: pd.DataFrame, results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Put empty and duplicate rows back: same number of rows and same order as the input file.
    Rows are matched by input_row, never by position, so results cannot shift.
    """
    is_empty = prepared_df["row_status"] == "empty"
    is_duplicate = prepared_df["row_status"] == "duplicate"

    # Duplicates take the result of the row they duplicate, all others their own
    source_row = prepared_df["input_row"].mask(is_duplicate, prepared_df["duplicate_of_row"])
    full = results_df.reindex(source_row)
    full.index = prepared_df.index

    # Removed rows used no time or tokens: 0 keeps the totals correct
    for col in USAGE_COLUMNS:
        no_usage = "none" if col == "tools_used" else 0
        full[col] = full[col].mask(is_empty | is_duplicate, no_usage)

    # Fixed values for empty rows
    empty_values = {
        "isco": "9999",
        "pct_certain": 100,
        "pct_serious": 0,
        "isco_title": NOT_CLASSIFIABLE_TITLE,
        "isei": 0,
        "explanation": "Empty job and description fields.",
        "company": "none",
        "company_info": "none",
        "needs_information": "no",
        "isco_before_lookup": "none",
        "model": "not used",
    }
    for col, value in empty_values.items():
        if col not in INTEGER_COLUMNS:
            full[col] = full[col].astype(object)
        full[col] = full[col].mask(is_empty, value)

    return pd.concat([prepared_df, full], axis=1)



def load_progress(progress_file: Path, run_id: str) -> Dict[str, Dict[str, Any]]:
    """
    Load the results saved by an earlier run that stopped early, as {text: result}.
    Results made with other settings (another run_id) are ignored.
    """
    saved = {}
    if progress_file.exists():
        for line in progress_file.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue  # empty line, or a line cut off by a crash
            if entry["run_id"] == run_id:
                saved[entry["text"]] = entry["result"]
    return saved


def save_progress(progress_file: Path, run_id: str, text: str, result: Dict[str, Any]):
    """Add one finished result to the progress file."""
    entry = {"run_id": run_id, "text": text, "result": result}
    with open(progress_file, "a", encoding="utf-8") as f:
        # Starting with a new line keeps this entry readable if the previous one was cut off
        f.write("\n" + json.dumps(entry, ensure_ascii=False))