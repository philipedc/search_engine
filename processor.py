import json
import nltk
import os
from collections import defaultdict
import math

# Ensure NLTK data is downloaded once.
try:
    nltk.data.find('corpora/stopwords')
except nltk.downloader.DownloadError:
    print("Downloading NLTK stopwords...")
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except nltk.downloader.DownloadError:
    print("Downloading NLTK punkt tokenizer...")
    nltk.download('punkt')

# TODO: Add support for memory constraints
class QueryProcessor:
    def __init__(self, metadata_path):
        self.metadata_path = metadata_path
        self.inverted_index = self.load_json("inverted_index.jsonl", key="term", values=["postings"])
        self.document_index = self.load_json("document_index.jsonl", key="id", values=["title"])
        self.term_lexicon = self.load_json("term_lexicon.jsonl", key="term", values=["frequency"])
        self.stemmer = nltk.stem.PorterStemmer()
        self.stop_words = nltk.corpus.stopwords.words('english')
        self.num_documents = len(self.document_index)

    # TODO: avoid loading the whole file if possible
    def load_json(self, filename, key: str, values: list):
        """Loads an index file from the index directory."""
        filepath = os.path.join(self.metadata_path, filename)
        try:
            with open(filepath, 'r') as f:
                data = {}
                for line in f:
                    entry = json.loads(line)
                    
                    for value in values:
                        data[entry[key]] = entry[value]

                return data
        except FileNotFoundError:
            print(f"Error: Index file '{filename}' not found in '{self.metadata_path}'.")
            exit(1)

    def preprocess_query(self, query):
        """Tokenizes, removes stop words, and stems the query."""
        tokens = nltk.word_tokenize(query.lower())
        processed_tokens = [self.stemmer.stem(token) for token in tokens if token.isalnum() and token not in self.stop_words]
        return processed_tokens

    def get_postings(self, term):
        """Retrieves the postings list for a given term from the inverted index."""
        return self.inverted_index.get(term, [])

    def daat_and(self, query_terms):
        """Performs conjunctive document-at-a-time (DAAT) matching for AND queries."""
        if not query_terms:
            return []

        postings_lists = [self.get_postings(term) for term in query_terms if term in self.inverted_index]

        if not postings_lists:
            return []

        # Sort postings lists by length for efficiency
        postings_lists.sort(key=len)

        results = postings_lists[0]
        for i in range(1, len(postings_lists)):
            results.intersection_update(postings_lists[i])

        return list(results)

    def calculate_tfidf(self, query_terms, document_ids):
        """Calculates TF-IDF scores for the given documents and query terms."""
        scores = defaultdict(float)
        for doc_id in document_ids:
            for term in query_terms:
                if term in self.inverted_index and doc_id in self.inverted_index[term]:
                    # Term Frequency (TF) - raw count in the document (simplified to binary presence)
                    tf = 1

                    # Inverse Document Frequency (IDF)
                    df = len(self.inverted_index.get(term, []))
                    idf = math.log(self.num_documents / (df + 1))

                    scores[doc_id] += tf * idf
        return scores

    def calculate_bm25(self, query_terms, document_ids, k1=1.2, b=0.75):
        """Calculates BM25 scores for the given documents and query terms."""
        scores = defaultdict(float)
        # For simplicity, let's assume all documents have an average length
        avg_doc_len = self.num_documents # A very rough approximation

        for doc_id in document_ids:
            for term in query_terms:
                if term in self.inverted_index and doc_id in self.inverted_index[term]:
                    # Term Frequency (TF) in the document
                    tf = self.term_lexicon[term] 

                    # Document Frequency (DF)
                    df = len(self.inverted_index.get(term, []))

                    # Inverse Document Frequency (IDF)
                    idf = math.log((self.num_documents - df + 0.5) / (df + 0.5) + 1)

                    # Document length normalization (simplified)
                    doc_len = 1 # Assuming all docs have roughly the same length for this basic implementation
                    denominator = tf + k1 * (1 - b + b * (doc_len / avg_doc_len))
                    bm25_score = (idf * tf * (k1 + 1)) / denominator
                    scores[doc_id] += bm25_score
        return scores

    def process_query(self, query: str, n: int, ranker: str):
        """Processes a single query and returns the top n results."""
        processed_terms = self.preprocess_query(query)
        relevant_document_ids = self.daat_and(processed_terms)

        if not relevant_document_ids:
            return []

        if ranker == "TFIDF":
            scores = self.calculate_tfidf(processed_terms, relevant_document_ids)
        elif ranker == "BM25":
            scores = self.calculate_bm25(processed_terms, relevant_document_ids)
        else:
            raise ValueError(f"Unknown ranker: {ranker}")

        # Sort results by score in descending order
        ranked_results = sorted(scores.items(), reverse=True)
        top = ranked_results[:n]

        results = []
        for doc_id, score in top:
            results.append({"id": doc_id, "score": score})

        return {"query": query, "results": results}

    def run_queries(self, queries_path: str, ranker: str, n: int):
        """Runs all queries from the given file."""
        results = []
        try:
            with open(queries_path, 'r') as f:
                for line in f:
                    query = line.strip()
                    if query:
                        results.append(self.process_query(query, n, ranker))
        except FileNotFoundError:
            print(f"Error: Queries file '{queries_path}' not found.")
            exit(1)
        return results
