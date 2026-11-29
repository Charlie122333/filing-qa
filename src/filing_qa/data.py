"""Load FinanceBench questions and documents, and make the dev/test split."""
import json
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def load_questions(cfg):
    root = Path(cfg["paths"]["financebench"])
    return pd.read_json(root / "data" / "financebench_open_source.jsonl", lines=True)


def load_documents(cfg):
    root = Path(cfg["paths"]["financebench"])
    return pd.read_json(root / "data" / "financebench_document_information.jsonl", lines=True)


def pdf_path(cfg, doc_name):
    return Path(cfg["paths"]["financebench"]) / "pdfs" / f"{doc_name}.pdf"


def split_questions(df, n_dev, seed):
    # train_test_split returns (rest, held-out); the 40 held-out questions are dev.
    test, dev = train_test_split(
        df, test_size=n_dev, stratify=df["question_type"], random_state=seed
    )
    return dev, test


def save_split(dev, test, dropped_ids, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    split = {
        "dev": sorted(dev["financebench_id"].tolist()),
        "test": sorted(test["financebench_id"].tolist()),
        "dropped": sorted(dropped_ids),
    }
    path.write_text(json.dumps(split, indent=2))