import pytest

from inverted_index import InvertedIndex, PostingList


# module ensure the index is built only once per test session
@pytest.fixture(scope="module")
def built_index():
    def fake_loader():
        yield {"id": 0, "Title": "the cat"}
        yield {"id": 1, "Title": "cat sat on the mat"}
        yield {"id": 2, "Title": "cat and dog"}

    # ["on", "the", "and"] are stop words, so they are excluded from the index
    index = InvertedIndex()
    index.build(fake_loader)
    return index


def test_process_string(built_index):
    string = "the cat sat on the mat"
    expected = ["cat", "sat", "mat"]
    result = built_index._process_string(string)
    assert result == expected


def test_posting_list():
    posting_list = PostingList()
    posting_list.add(1, 1)
    posting_list.add(2, 2)
    posting_list.add(3, 3)
    assert posting_list.doc_ids == [1, 2, 3]
    assert posting_list.term_frequencies == [1, 2, 3]


def test_add_document():
    index = InvertedIndex()
    index._add_document({"id": 0, "title": "cat sat mat"})
    index._add_document({"id": 1, "title": "dog barks"})

    assert index.total_terms == 5
    assert index.documents_lenght == {0: 3, 1: 2}
    assert index.num_documents == 2


def test_build(built_index):
    assert built_index.inverted_index["cat"].doc_ids == [0, 1, 2]
    assert built_index.inverted_index["cat"].term_frequencies == [1, 1, 1]
    assert built_index.inverted_index["dog"].doc_ids == [2]
    assert built_index.inverted_index["dog"].term_frequencies == [1]
    assert built_index.inverted_index["mat"].doc_ids == [1]
    assert built_index.inverted_index["mat"].term_frequencies == [1]
    assert built_index.inverted_index["sat"].doc_ids == [1]
    assert built_index.inverted_index["sat"].term_frequencies == [1]

    assert built_index.avg_doc_length == 2


def test_calculate_bm25(built_index):
    assert built_index._calculate_bm25(
        "cat", tf=2, doc_lenght=3
    ) > built_index._calculate_bm25("cat", tf=1, doc_lenght=3)
    assert built_index._calculate_bm25(
        "cat", tf=2, doc_lenght=3
    ) > built_index._calculate_bm25("cat", tf=2, doc_lenght=4)


def test_wand(built_index):
    results_dog = built_index._wand(["dog"], k=1)
    assert len(results_dog) == 1, "There's exactly one dog"
    results_mat = built_index._wand(["mat"], k=1)
    assert len(results_mat) == 1, "There's exactly one mat"
    results_cat = built_index._wand(["cat"])
    assert len(results_cat) == 3, "There's exactly three cats"


# @pytest.mark.parametrize(
#     "query, limit, strategy, expected_order",
#     [
#         ("dog", 10, "BM25", [3]),
#         ("mat", 10, "BM25", [2]),
#         ("unicorn", 10, "BM25", []),
#     ],
# )
# def test_process_query_ranking(built_index, query, limit, strategy, expected_order):
#     results = built_index.process_query(query, limit, strategy)

#     clean_results = []
#     for result in results:
#         clean_results.append(result[0])

#     assert clean_results == expected_order
