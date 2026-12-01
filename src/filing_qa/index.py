"""Chunk pages, embed the chunks, and search a filing's pages."""
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


# ---------- Chunking ----------

def chunk_page(text, tokenizer, max_tokens):
    """Split one page into chunks of whole lines, each at most max_tokens tokens.

    Lines longer than max_tokens are split by tokens. Returns a list of strings.
    """
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return []

    # Token count for every line, in one tokenizer call.
    counts = [len(ids) for ids in tokenizer(lines, add_special_tokens=False)["input_ids"]]

    chunks = []
    current, current_tokens = [], 0
    for line, n in zip(lines, counts):
        if n > max_tokens:
            # One line is longer than the budget: close the current chunk,
            # then cut the line itself into pieces of at most max_tokens.
            if current:
                chunks.append("\n".join(current))
                current, current_tokens = [], 0
            chunks.extend(split_long_line(line, tokenizer, max_tokens))
            continue
        if current_tokens + n > max_tokens:
            # Adding this line would go over the budget: close the chunk first.
            chunks.append("\n".join(current))
            current, current_tokens = [], 0
        current.append(line)
        current_tokens += n

    if current:
        chunks.append("\n".join(current))
    return chunks


def split_long_line(line, tokenizer, max_tokens):
    """Cut one line into pieces of at most max_tokens tokens, keeping the original text."""
    offsets = tokenizer(line, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    pieces = []
    for i in range(0, len(offsets), max_tokens):
        window = offsets[i : i + max_tokens]
        start, end = window[0][0], window[-1][1]
        pieces.append(line[start:end])
    return pieces


def chunk_pages(pages, tokenizer, max_tokens):
    """Chunk every page. Returns a DataFrame with columns doc_name, page, chunk, text."""
    rows = []
    for r in pages.itertuples():
        for i, text in enumerate(chunk_page(r.text, tokenizer, max_tokens)):
            rows.append({"doc_name": r.doc_name, "page": r.page, "chunk": i, "text": text})
    return pd.DataFrame(rows, columns=["doc_name", "page", "chunk", "text"])


# ---------- Building the index ----------

def index_dir(cfg, max_tokens):
    """Folder holding the index for one chunk budget."""
    return Path(cfg["paths"]["index_dir"]) / f"tokens{max_tokens}"


def build_index(cfg, pages, model, max_tokens):
    """Chunk and embed each filing in pages.

    Saves, per filing, <doc_name>.npy (embeddings, shape (n_chunks, embed_dim))
    and <doc_name>.parquet (one row per chunk, same order). Skips filings already built.
    """
    out_dir = index_dir(cfg, max_tokens)
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = list(pages.groupby("doc_name"))
    for k, (doc_name, doc_pages) in enumerate(groups, start=1):
        emb_path = out_dir / f"{doc_name}.npy"
        meta_path = out_dir / f"{doc_name}.parquet"
        if emb_path.exists() and meta_path.exists():
            print(f"[{k}/{len(groups)}] {doc_name}: already built", flush=True)
            continue

        chunks = chunk_pages(doc_pages, model.tokenizer, max_tokens)
        texts = list(chunks["text"])
        counts = [len(ids) for ids in model.tokenizer(texts, add_special_tokens=False)["input_ids"]]
        embs = model.encode(texts, batch_size=64, normalize_embeddings=True)

        np.save(emb_path, embs)
        chunks.to_parquet(meta_path, index=False)  # written last, so it marks the filing as done
        print(f"[{k}/{len(groups)}] {doc_name}: {len(chunks)} chunks, "
              f"largest {max(counts, default=0)} tokens", flush=True)


# ---------- Searching ----------

class Retriever:
    """Searches one chunk index. Returns whole pages, ranked by their best chunk."""

    def __init__(self, cfg, max_tokens, use_prefix, model=None):
        self.cfg = cfg
        self.dir = index_dir(cfg, max_tokens)
        self.prefix = cfg["retrieval"]["query_prefix"] if use_prefix else ""
        self.model = model or SentenceTransformer(cfg["retrieval"]["model"])
        self._docs = {}  # filings already loaded from disk

    def _load(self, doc_name):
        if doc_name not in self._docs:
            embs = np.load(self.dir / f"{doc_name}.npy")
            meta = pd.read_parquet(self.dir / f"{doc_name}.parquet")
            pages = pd.read_parquet(Path(self.cfg["paths"]["pages_dir"]) / f"{doc_name}.parquet")
            page_text = dict(zip(pages["page"], pages["text"]))
            self._docs[doc_name] = (embs, meta, page_text)
        return self._docs[doc_name]

    def search(self, doc_name, query, k):
        """Top-k pages of one filing for a query, as dicts with page, score, text."""
        embs, meta, page_text = self._load(doc_name)
        q = self.model.encode(self.prefix + query, normalize_embeddings=True)  # (embed_dim,)
        scores = embs @ q                                                      # (n_chunks,)
        page_scores = pd.Series(scores).groupby(meta["page"].to_numpy()).max().nlargest(k)
        return [{"page": int(p), "score": float(s), "text": page_text[p]}
                for p, s in page_scores.items()]