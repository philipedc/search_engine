import pytest
from inverted_index import InvertedIndex

# module ensure the index is built only once per test session
@pytest.fixture(scope="module")
def built_index():
    def fake_loader():
        yield ("doc1", {"Title": "the cat"})
        yield ("doc2", {"Title": "cat sat on the mat"})
        yield ("doc3", {"Title": "cat and dog"})

    index = InvertedIndex(
        memory_limit_mb=1024,
        num_processes=1,
        document_loader=fake_loader()
    )
    index.build()
    return index


def test_build(built_index):

    # ["on", "the", "and"] are stop words, so they are excluded from the index
    assert built_index.inverted_index == {
        "cat": [
            ("doc1", [1]),
            ("doc2", [0, 5]),
            ("doc3", [0]),
        ],
        "dog": [
            ("doc3", [1]),
        ],
        "mat": [
            ("doc2", [4]),
        ],
        "sat": [
            ("doc2", [2]),
        ],
    }

    assert built_index.term_lexicon == {
        "cat": 3,
        "dog": 1,
        "mat": 1,
        "sat": 1,
    }

    assert built_index.document_index == {
        "doc1": "the cat",
        "doc2": "cat sat on the mat",
        "doc3": "cat and dog",
    }

@pytest.mark.parametrize("query, limit, strategy, expected", [
    (
        "cat", 
        10, 
        "BM25", 
        [("doc2", [0, 5], 1.0), ("doc1", [1], 0.5), ("doc3", [0], 0.5)]
    ),
    (
        "dog", 
        10, 
        "BM25", 
        [("doc3", [1], 0.5)]
    ),
    (
        "mat", 
        10, 
        "BM25", 
        [("doc2", [4], 1.0)]
    ),
    (
        "unicorn",
        10, 
        "BM25", 
        [] 
    ),
])
def test_process_query(built_index, query, limit, strategy, expected):
    """
    Tests that the query engine returns the expected document list 
    for various search terms.
    """
    results = built_index.process_query(query, limit, strategy)
    
    assert [(doc_id, positions) for doc_id, positions, score in results] == [(doc_id, positions) for doc_id, positions, score in expected]