import csv
from typing import Dict, Iterator, Tuple


def _corpus_loader(
    corpus_path: str,
) -> Iterator[Tuple[int, Dict[str, str]]]:
    """
    Yields (doc_id, fields)
    """
    with open(corpus_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for doc_id, fields in enumerate(reader):
            yield doc_id, fields
