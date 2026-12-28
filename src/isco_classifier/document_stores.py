"""
Document stores for RAG retrieval using ChromaDB with vector (semantic) search.
"""
import hashlib
import json
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
import re


# Default data paths - can be overridden
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
EMBEDDING_MODEL = "text-embedding-3-small"


class RAGStore:
    """Wrapper for ChromaDB with vector (semantic) search."""
    
    def __init__(self, db_path: str, collection_name: str, openai_client):
        """Initialize the RAG store."""
        self.collection_name = collection_name        
        self.client = chromadb.PersistentClient(
            path=db_path,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Use OpenAI embeddings
        self.embedding_function = embedding_functions.OpenAIEmbeddingFunction(
            api_key=openai_client.api_key,
            model_name=EMBEDDING_MODEL
        )
        
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"}
        )
    
    def update(self, chunks: List[Dict[str, Any]]):
        """
        Make sure the store contains exactly these chunks.
        Rebuilds it if the data, the way chunks are built or the embedding model changed,
        or if an earlier build was interrupted. Otherwise nothing is embedded again.
        """
        content = json.dumps([EMBEDDING_MODEL, chunks], ensure_ascii=False)
        fingerprint = hashlib.sha256(content.encode("utf-8")).hexdigest()

        saved_fingerprint = (self.collection.metadata or {}).get("fingerprint")
        if saved_fingerprint == fingerprint and self.collection.count() == len(chunks):
            print(f"{self.collection_name}: up to date ({len(chunks)} chunks).")
            return

        print(f"{self.collection_name}: new or changed data, embedding {len(chunks)} chunks...")
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine", "fingerprint": fingerprint}
        )

        # ChromaDB handles embedding and indexing automatically
        self.collection.add(
            documents=[chunk['text'] for chunk in chunks],
            metadatas=[{'context': chunk['context']} for chunk in chunks],
            ids=[f"chunk_{i}" for i in range(len(chunks))]
        )
        print(f"{self.collection_name}: done.")
    
    def find_terms(self, text: str, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Find the entries whose term is literally in the text (upper/lower case is ignored).
        Needed for short terms such as 'ka', which the search by meaning often misses.
        """
        entries = self.collection.get()
        matches = []
        for doc, metadata in zip(entries['documents'], entries['metadatas']):
            context = metadata['context']
            # Terms can have several spellings: 'Chef/Cheffe' or 'Hausfrau, Hausmann'
            terms = [t.strip() for t in context.split(',')]
            for term in list(terms):
                parts = [p.strip() for p in term.split('/')]
                if len({len(p.split()) for p in parts}) == 1:
                    terms.extend(parts)
            found = [t for t in terms if t and re.search(rf"(?<!\w){re.escape(t)}(?!\w)", text, re.IGNORECASE)]
            if found:
                matches.append((max(found, key=len).casefold(), {'text': doc, 'context': context}))

        # 'Mère au foyer' also contains 'Foyer' (an insurance company): keep only the longer term
        matches = [(term, entry) for term, entry in matches
                   if not any(term != other and term in other for other, _ in matches)]
        return [entry for _, entry in matches[:limit]]    
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for relevant chunks using vector (semantic) retrieval.
        ChromaDB uses cosine similarity by default (equivalent to vector search).
        """
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k
        )
        
        # Format results
        formatted_results = []
        if results['documents'] and results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                formatted_results.append({
                    'text': doc,
                    'context': results['metadatas'][0][i].get('context', ''),
                    'distance': results['distances'][0][i] if results['distances'] else None
                })
        
        return formatted_results


def isco_to_chunks(isco_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert ISCO DataFrame to document chunks."""
    chunks = []
    
    for _, row in isco_df.iterrows():
        code = row["ISCO 08 Code"]
        title = row["Title EN"]
        context = f"ISCO {code}: {title}"
        
        # Build text from all relevant columns
        text_parts = []
        for col in row.index:
            if col not in ["ISCO 08 Code", "Title EN", "Level"]:
                value = row[col]
                if pd.notna(value) and str(value).strip():
                    text_parts.append(f"## {col}\n\n{value}")
        
        text = "\n\n".join(text_parts)
        
        if text.strip():
            chunks.append({
                'context': context,
                'text': f"{context}\n\n{text}"
            })
    
    return chunks


def glossary_to_chunks(glossary_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert glossary DataFrame to document chunks."""
    chunks = []
    
    for _, row in glossary_df.iterrows():
        chunks.append({
            'context': row['context'],
            'text': f"{row['context']}: {row['text']}"
        })
    
    return chunks


def pad_isco_codes(text: str) -> str:
    """Pad ISCO codes to 4 digits with trailing zeros. Only the name 'ISCO-08' is left alone."""
    return re.sub(r'\b(?!(?<=ISCO-)08\b)(\d{1,3})\b', lambda m: m.group(1).ljust(4, '0'), text)

def load_isco_table(data_dir: Path) -> pd.DataFrame:
    """
    Load the ISCO-08 table with 4-character string codes ('0110', '7000', '2311'),
    plus German/French titles, ISEI values and Luxembourg-specific notes.
    Single place where codes are padded: use this everywhere the ISCO table is needed.
    """
    data_dir = Path(data_dir)

    # Read everything as text so leading zeros are never lost
    isco_df = pd.read_csv(data_dir / "ISCO-08 EN Structure and definitions.csv", dtype=str)

    # All codes in the file have 4 digits. Excel removes leading zeros when it saves a CSV
    # (0110 becomes 110), so put them back
    isco_df["ISCO 08 Code"] = isco_df["ISCO 08 Code"].str.strip().str.zfill(4)

    isco_df = isco_df.drop(columns=["Level", "Notes"], errors="ignore")

    # Pad code references inside the text columns (e.g. "sub-major group 14")
    text_cols = [c for c in isco_df.columns if c != "ISCO 08 Code"]
    for col in text_cols:
        isco_df[col] = isco_df[col].apply(lambda x: pad_isco_codes(x) if pd.notna(x) else x)

    # A broad group and a unit group can end up with the same padded code
    # (e.g. 112 and 1120): keep the last, i.e. the most specific one
    isco_df = isco_df.drop_duplicates(subset=["ISCO 08 Code"], keep="last")

    # German/French titles and ISEI values
    isco_de_fr = pd.read_csv(data_dir / "isco08_de_fr.csv", dtype=str)
    isco_de_fr["ISCO 08 Code"] = isco_de_fr["ISCO 08 Code"].str.strip().str.zfill(4)
    isco_de_fr["ISEI value"] = pd.to_numeric(isco_de_fr["ISEI value"]).round().astype("Int64")
    unknown = sorted(set(isco_df["ISCO 08 Code"]) - set(isco_de_fr["ISCO 08 Code"]))
    if unknown:
        raise ValueError(f"ISCO codes not found in isco08_de_fr.csv (not padded to 4 digits?): {unknown[:10]}")
    isco_df = isco_df.merge(isco_de_fr, on="ISCO 08 Code", how="left")

    # Column order: Title EN, Title DE/FR, ISEI value, rest
    cols = [c for c in isco_df.columns if c not in ("Title DE/FR", "ISEI value")]
    title_idx = cols.index("Title EN")
    cols[title_idx + 1:title_idx + 1] = ["Title DE/FR", "ISEI value"]
    isco_df = isco_df[cols]

    # Luxembourg-specific notes
    isco_lux = pd.read_csv(data_dir / "ISCO-08 Luxembourg.csv", dtype=str)
    isco_lux["ISCO 08 Code"] = isco_lux["ISCO 08 Code"].str.strip().str.zfill(4)
    isco_df = isco_df.merge(isco_lux, on="ISCO 08 Code", how="left")

    return isco_df.reset_index(drop=True)

def create_isco_store(db_path: str, openai_client, data_dir: Path = DEFAULT_DATA_DIR) -> RAGStore:
    """Open the ISCO store and rebuild it if the ISCO data changed."""
    store = RAGStore(db_path, "isco_collection", openai_client)
    store.update(isco_to_chunks(load_isco_table(data_dir)))
    return store


def create_glossary_store(db_path: str, openai_client, data_dir: Path = DEFAULT_DATA_DIR) -> RAGStore:
    """Open the glossary store and rebuild it if the glossary or school data changed."""
    store = RAGStore(db_path, "glossary_collection", openai_client)

    # School abbreviations
    schools_df = pd.read_csv(data_dir / "l1_schools_2025.csv")
    schools_df = schools_df.rename(columns={"codeSchool": "context", "name": "text"})
    schools_df["text"] = "Abbreviation for " + schools_df["text"] + ", a secondary school"

    # Glossary terms
    glossary_df = pd.read_csv(data_dir / "glossary.csv")

    combined_df = pd.concat([schools_df, glossary_df], ignore_index=True)
    store.update(glossary_to_chunks(combined_df))
    return store