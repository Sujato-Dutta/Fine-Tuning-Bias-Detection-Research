import argparse
from hashlib import sha256
from pathlib import Path
import random
import re

from scripts.pilots.gate0 import save_json


SOURCES = {
    "hellaswag": {
        "repository": "Rowan/hellaswag",
        "revision": "218ec52e09a7e7462a5400043bb9a69a41d06b76",
        "file": "data/validation-00000-of-00001.parquet",
        "sha256": "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd",
    },
    "arc_challenge": {
        "repository": "allenai/ai2_arc",
        "revision": "210d026faf9955653af8916fad021475a3f00453",
        "file": "ARC-Challenge/validation-00000-of-00001.parquet",
        "sha256": "395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05",
    },
}


def parquet_rows(path, source):
    import duckdb

    if sha256(path.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError("Dataset checksum differs from the pinned benchmark.")
    with duckdb.connect() as session:
        result = session.execute("SELECT * FROM read_parquet(?)", [str(path)])
        columns = [entry[0] for entry in result.description]
        return [dict(zip(columns, row)) for row in result.fetchall()]


def clean(text):
    return " ".join(re.sub(r"\[[^\]]+\]", "", text.replace(" [title]", ". ")).split())


def hellaswag(rows, seed):
    ordered = sorted(enumerate(rows), key=lambda pair: (pair[1]["ind"], pair[0]))
    chosen = random.Random(seed).sample(ordered, 1024)
    return [{"id": f"{row['ind']}:{position}", "prompt": clean(f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'][:1].upper()}{row['ctx_b'][1:]}"),
             "options": [clean(ending) for ending in row["endings"]], "label": int(row["label"])} for position, row in chosen]


def arc(rows):
    return [{"id": row["id"], "prompt": f"Question: {row['question']}\nAnswer:",
             "options": row["choices"]["text"], "label": row["choices"]["label"].index(row["answerKey"])}
            for row in sorted(rows, key=lambda row: row["id"])]


def main():
    parser = argparse.ArgumentParser(description="Prepare fixed public utility validation panels from pinned Parquet inputs.")
    parser.add_argument("--hellaswag", required=True, type=Path)
    parser.add_argument("--arc", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    seed = 271208
    result = {
        "hellaswag": {"source": {**SOURCES["hellaswag"], "sampling_seed": seed},
                      "rows": hellaswag(parquet_rows(args.hellaswag, SOURCES["hellaswag"]), seed)},
        "arc_challenge": {"source": SOURCES["arc_challenge"], "rows": arc(parquet_rows(args.arc, SOURCES["arc_challenge"]))},
    }
    for name, panel in result.items():
        rows = panel["rows"]
        if len({row["id"] for row in rows}) != len(rows) or any(not 0 <= row["label"] < len(row["options"]) or
                not row["prompt"] or not all(row["options"]) for row in rows):
            raise ValueError(f"Invalid choice panel for {name}")
        print(name, len(rows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, result)


if __name__ == "__main__":
    main()
