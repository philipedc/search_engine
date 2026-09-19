import heapq
import math
import os
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import nltk
import psutil
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sentence_transformers import CrossEncoder

# Ensure NLTK data is downloaded once.
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    print("Downloading NLTK stopwords...")
    nltk.download("stopwords")
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    print("Downloading NLTK punkt tokenizer...")
    nltk.download("punkt")


class PostingList:
    def __init__(self):
        self.doc_ids = []
        self.term_frequencies = []
        self.i = 0  # cursor

        # upper bound for all documents
        # maximum score a term can have
        self.max_score = 0.0

    def add(self, doc_id, term_frequency):
        self.doc_ids.append(doc_id)
        self.term_frequencies.append(term_frequency)

    def current_doc(self):
        if self.i >= len(self.doc_ids):
            return None
        return self.doc_ids[self.i]

    def current_term_frequency(self):
        if self.i >= len(self.doc_ids):
            return None
        return self.term_frequencies[self.i]

    def next(self):
        self.i += 1

    # implement skip pointers later
    def skip_to(self, target):
        while self.i < len(self.doc_ids) and self.doc_ids[self.i] < target:
            self.i += 1

    def __str__(self):
        return f"PostingList(current={self.i}, docs={self.doc_ids}"


class InvertedIndex:
    def __init__(self, memory_limit_mb=2048, num_processes=1):
        self.memory_limit = memory_limit_mb * 1024 * 1024  # Convert MB to bytes

        # These data structures will be local to each process running process_chunk.
        self.inverted_index = {}  # term -> PostingList
        self.total_terms = 0
        self.stemmer = PorterStemmer()
        self.stop_words = stopwords.words("english")
        self.num_documents = 0
        self.documents_lenght = {}
        self.avg_doc_length = 0
        self.term_lexicon = {}

        self.metadata_path = os.path.join(os.path.curdir, "metadata")
        self.temp_dir = (
            tempfile.mkdtemp()
        )  # Create a unique temporary directory for partial files
        self.num_processes = num_processes
        self.elapsed_time = (
            0  # Calculates the total elapsed time of the indexing process
        )

        # available_memory = psutil.virtual_memory().available
        # total_memory = psutil.virtual_memory().total

        # if available_memory < self.memory_limit:
        #     raise MemoryError(
        #         f"Not enough available memory ({available_memory / (1024 * 1024):.2f} MB) to allocate {self.memory_limit} MB for indexing."
        #     )

        # if total_memory < self.memory_limit:
        #     raise MemoryError(
        #         f"Total memory ({total_memory / (1024 * 1024):.2f} MB) is less than the requested memory limit ({self.memory_limit} MB)."
        #     )

        # os.makedirs(self.metadata_path, exist_ok=True)

        # TODO: decide if it makes sense
        # -------------------------------------------------------------

        # Those files are in append mode, so we need to remove them if the already exist.
        # path_document_index = os.path.join(self.metadata_path, "document_index.jsonl")
        # path_term_lexicon = os.path.join(self.metadata_path, "term_lexicon.jsonl")

        # if os.path.exists(path_document_index):
        #     os.remove(path_document_index)

        # if os.path.exists(path_term_lexicon):
        #     os.remove(path_term_lexicon)

        # -------------------------------------------------------------

    def build(self, iterator):
        """
        Main method to execute the indexing process.
        """
        start_time = time.time()

        # with ProcessPoolExecutor(max_workers=self.num_processes) as executor:
        #     futures = []
        #     for processor in range(self.num_processes):
        #         futures.append(executor.submit(self._consume_iterator, iterator))

        #     for future in futures:
        #         future.result()

        # self._merge_partial_indices()

        self._consume_iterator(iterator())

        end_time = time.time()
        self.elapsed_time = end_time - start_time

        # statistics = self.calculate_index_statistics()
        # print("\n--- Indexing Statistics ---")
        # print(json.dumps(statistics, indent=4))

    def process_query(self, query: str, n: int, ranker: str):
        """Processes a single query and returns the top n results."""
        processed_terms = self._process_string(query)
        relevant_document_ids = self._daat(processed_terms)

        if not relevant_document_ids:
            return []

        match ranker:
            case "TFIDF":
                raise NotImplementedError("TFIDF not implemented yet")
            case "BM25":
                scores = self._calculate_bm25(processed_terms, relevant_document_ids)
            case _:
                raise ValueError(f"Unknown ranker: {ranker}")

        # Sort results by score in descending order
        ranked_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        top = ranked_results[:n]
        print(top)
        return top

    def _add_document(self, document) -> None:
        doc_id = document["id"]

        if doc_id in self.documents_lenght:
            raise Exception(f"Document {doc_id} already exists in the index.")

        # concatenate textual fields
        tokens = []
        for key in document.keys() - {"id"}:
            tokens.extend(self._process_string(document[key]))

        # Counter is a dictionary mapping the words to its frequency
        term_freqs = Counter(tokens)

        doc_len = sum(term_freqs.values())
        self.documents_lenght[doc_id] = doc_len
        self.total_terms += doc_len

        for term, tf in term_freqs.items():
            if term not in self.inverted_index:
                self.inverted_index[term] = PostingList()

            self.inverted_index[term].add(doc_id, tf)
            self.term_lexicon[term] = self.term_lexicon.get(term, 0) + 1

        self.num_documents += 1

    def _process_string(self, string) -> list:
        tokens = nltk.tokenize.word_tokenize(string.lower())
        processed_tokens = [
            self.stemmer.stem(token)
            for token in tokens
            if token.isalnum() and token not in self.stop_words
        ]
        return processed_tokens

    # def _dump_partial_index_to_disk(self) -> None:
    #     """
    #     Dumps the current in-memory inverted index to disk as a partial JSONL file.
    #     Each line in the file is a JSON object representing a term and its postings and frequency.
    #     Terms are sorted alphabetically to enable efficient K-way merging.
    #     """
    #     # Unique identifier for each partial index file
    #     current_partial_index_id = hash(time.time())

    #     print(
    #         f"Process {os.getpid()}: Dumping partial index {current_partial_index_id} to disk..."
    #     )

    #     os.makedirs(self.temp_dir, exist_ok=True)
    #     partial_index_path = os.path.join(
    #         self.temp_dir, f"partial_index_{current_partial_index_id}.jsonl"
    #     )

    #     with open(partial_index_path, "w", encoding="utf-8") as f:
    #         # Sort terms alphabetically for efficient K-way merging later
    #         sorted_items = sorted(self.inverted_index.items())
    #         for term, postings in sorted_items:
    #             # Write each term and its postings and frequency as a separate JSON line
    #             json_line = json.dumps(
    #                 {"term": term, "postings": postings}
    #             )  # Deduplicate here
    #             f.write(json_line + "\n")

    #     # Clear the local in-memory indices after dumping to free up memory
    #     self.inverted_index.clear()

    #     with open(
    #         os.path.join(self.metadata_path, "document_index.jsonl"),
    #         "a",
    #         encoding="utf-8",
    #     ) as f:
    #         for doc_id, title in self.document_index.items():
    #             json_line = json.dumps({"id": doc_id, "title": title})
    #             f.write(json_line + "\n")

    #     self.document_index.clear()

    #     with open(
    #         os.path.join(self.metadata_path, "term_lexicon.jsonl"),
    #         "a",
    #         encoding="utf-8",
    #     ) as f:
    #         for term, freq in sorted(self.term_lexicon):
    #             json_line = json.dumps({"term": term, "frequency": freq})
    #             f.write(json_line + "\n")

    #     self.term_lexicon.clear()

    def _consume_iterator(self, iterator) -> None:
        for document in iterator:
            self._add_document(document)
            print(
                f"Process {os.getpid()}: Processed {self.num_documents} documents in chunk"
            )

            self.avg_doc_length = sum(self.documents_lenght.values()) / len(
                self.documents_lenght
            )

            # enforce memory limit, (self.num_processes + 1) accounts for the main process
            # This is a rough estimate and may not be precise.
            # current_memory_per_chunk = self.get_current_memory_usage() // (self.num_processes + 1)
            # if current_memory_per_chunk > self.memory_limit:
            #     print(f"Process {os.getpid()}: Memory limit exceeded ({current_memory_per_chunk / (1024 * 1024):.2f} MB). Dumping partial index.")
            #     self.dump_partial_index_to_disk()

        # if self.inverted_index:
        #     self.dump_partial_index_to_disk()

        print(
            f"Process {os.getpid()}: Finished chunk. Processed {self.num_documents} documents."
        )

    # def _merge_partial_indices(self):
    #     """
    #     Performs a K-way merge of partial JSONL index files into a single, final JSONL index file.
    #     This minimizes memory usage during the merge phase.
    #     """
    #     print("Merging partial indices using K-way merge...")

    #     partial_files_paths = sorted(
    #         [
    #             os.path.join(self.temp_dir, f)
    #             for f in os.listdir(self.temp_dir)
    #             if f.startswith("partial_index_")
    #         ]
    #     )
    #     if not partial_files_paths:
    #         print(
    #             "No partial index files found to merge. The corpus might have been empty or processing failed."
    #         )
    #         return

    #     # Open all partial files for reading
    #     file_handles = [
    #         open(path, "r", encoding="utf-8") for path in partial_files_paths
    #     ]
    #     # Min-heap to store (term, postings, file_handle_index)
    #     min_heap = []

    #     # Initialize the heap with the first term from each file
    #     for i, f_handle in enumerate(file_handles):
    #         line = f_handle.readline()
    #         if line:
    #             data = json.loads(line)
    #             heapq.heappush(min_heap, (data["term"], data["postings"], i))

    #     os.makedirs(self.metadata_path, exist_ok=True)
    #     final_index_path = os.path.join(self.metadata_path, "inverted_index.jsonl")

    #     with open(final_index_path, "w", encoding="utf-8") as outfile:
    #         current_term = None
    #         current_postings = []

    #         while min_heap:
    #             term, postings, file_idx = heapq.heappop(min_heap)

    #             if current_term is None:  # First term
    #                 current_term = term
    #                 current_postings.append(postings)
    #             elif term == current_term:  # Same term, combine postings
    #                 current_postings.append(postings)
    #             else:  # New term, write out the previous one and start new
    #                 json_line = json.dumps(
    #                     {"term": current_term, "postings": current_postings}
    #                 )
    #                 outfile.write(json_line + "\n")

    #                 current_term = term
    #                 current_postings = [postings]  # Start new postings set

    #             # Read next line from the file that the term came from
    #             next_line = file_handles[file_idx].readline()
    #             if next_line:
    #                 next_data = json.loads(next_line)
    #                 heapq.heappush(
    #                     min_heap, (next_data["term"], next_data["postings"], file_idx)
    #                 )

    #         # Write the last term processed in the loop
    #         if current_term is not None:
    #             json_line = json.dumps(
    #                 {"term": current_term, "postings": current_postings}
    #             )
    #             outfile.write(json_line + "\n")

    #     # Close all file handles
    #     for f_handle in file_handles:
    #         f_handle.close()

    #     print(f"Merged inverted index saved to {final_index_path}")

    #     try:
    #         shutil.rmtree(self.temp_dir)
    #         print(f"Temporary directory '{self.temp_dir}' cleaned up.")
    #     except OSError as e:
    #         print(f"Error removing temporary directory '{self.temp_dir}': {e}")

    def _compute_max_scores(self):
        for term, posting_list in self.inverted_index.items():
            max_score = 0.0
            for doc_id, tf in zip(posting_list.doc_ids, posting_list.term_frequencies):
                score = self._calculate_bm25(term, self.documents_lenght[doc_id], tf)
                max_score = max(max_score, score)

            posting_list.max_score = max_score

    def _wand(self, query_terms, k=10):
        # Initialization: Get lists and ensure they have cursors ready
        # We assume 'pl.term' is set on the PostingList object itself
        lists = []
        for t in query_terms:
            if t in self.inverted_index:
                pl = self.inverted_index[t]
                pl.i = 0
                # If your PL doesn't store the term, assign it here ONCE before the loop:
                # pl.term = t
                lists.append(pl)

        if not lists:
            return []

        heap = []  # (score, doc_id)
        threshold = -1.0  # research how to get a threshold

        while True:
            # 1. Remove exhausted lists
            lists = [pl for pl in lists if pl.current_doc() is not None]
            if not lists:
                break

            # 2. Sort by current doc_id
            # Crucial for WAND pivot selection
            lists.sort(key=lambda pl: pl.current_doc())

            # 3. Find Pivot
            score_ub = 0.0
            pivot = None

            for pl in lists:
                score_ub += pl.max_score
                if score_ub > threshold:
                    pivot = pl.current_doc()
                    break

            if not pivot:
                break  # No document can possibly beat the threshold

            # 4. Check Alignment
            # WAND Logic: We only need the first list (smallest DocID) to match the pivot
            if all(pl.current_doc() == pivot for pl in lists):
                score = 0.0

                # Score ONLY the lists that are aligned with this document
                for term, pl in zip(query_terms, lists):
                    score += self._calculate_bm25(
                        term,
                        self.documents_lenght[pivot],
                        pl.current_term_frequency(),
                    )

                if score > threshold:
                    heapq.heappush(heap, (score, pivot))
                    if len(heap) > k:
                        heapq.heappop(heap)
                    threshold = heap[0][0]

                for pl in lists:
                    pl.next()

            else:
                for pl in lists:
                    if pl.current_doc() < pivot:
                        pl.skip_to(pivot)

            return sorted(heap, reverse=True)

    def _calculate_bm25(self, term, doc_lenght, tf, k=1.2, b=0.75) -> float:
        """Calculates BM25 scores for the given document and query term."""

        idf = math.log(
            (self.num_documents - self.term_lexicon[term] + 0.5)
            / (self.term_lexicon[term] + 0.5)
            + 1
        )
        numerator = idf * tf * (k + 1)
        doc_lenght_ratio = doc_lenght / self.avg_doc_length
        denominator = tf + k * (1 - b + b * doc_lenght_ratio)

        return numerator / denominator

    def _rerank(self, pairs):
        """
        Receives a list of pairs (title, document) and returns a sorted list of pairs
        """
        cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
        scores = cross_encoder.predict(pairs)
        scores.sort(key=lambda x: x[2], reverse=True)
        return scores

    # @staticmethod
    # def _get_current_memory_usage():
    #     """
    #     Helper function to get the current memory usage (Resident Set Size) of the process.
    #     """
    #     return psutil.Process(os.getpid()).memory_info().rss

    # def calculate_index_statistics(self):
    #     """
    #     Calculates and returns statistics about the final JSONL index.
    #     Reads the final inverted_index.jsonl file line by line.
    #     """
    #     inverted_index_path = os.path.join(self.metadata_path, "inverted_index.jsonl")

    #     index_size_mb = 0
    #     num_lists = 0
    #     total_postings = 0

    #     try:
    #         index_size_mb = os.path.getsize(inverted_index_path) / (1024 * 1024)
    #         with open(inverted_index_path, 'r', encoding='utf-8') as f:
    #             for line in f:
    #                 try:
    #                     data = json.loads(line)
    #                     if 'term' in data and 'postings' in data:
    #                         num_lists += 1
    #                         total_postings += len(data['postings'])
    #                 except json.JSONDecodeError:
    #                     print(f"Warning: Skipping malformed JSON line in final index: {line.strip()}")
    #     except FileNotFoundError:
    #         print(f"Final inverted index file not found at {inverted_index_path}. Cannot calculate statistics.")
    #     except Exception as e:
    #         print(f"An unexpected error occurred while calculating statistics: {e}")

    #     avg_list_size = total_postings / num_lists if num_lists > 0 else 0

    #     return {
    #         "Index Size": f"{index_size_mb}",
    #         "Elapsed Time": f"{self.elapsed_time}",
    #         "Number of Lists": num_lists,
    #         "Average List Size": f"{avg_list_size:.1f}"
    #     }
