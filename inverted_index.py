import json
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sentence_transformers import CrossEncoder
import psutil
import os
import time
import tempfile
from concurrent.futures import ProcessPoolExecutor
import heapq
import shutil

# Ensure NLTK data is downloaded once.
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    print("Downloading NLTK stopwords...")
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("Downloading NLTK punkt tokenizer...")
    nltk.download('punkt')

# TODO: implement best-effort
# queries should not take over 1 second
class InvertedIndex:
    def __init__(self, memory_limit_mb, num_processes, document_loader):
        self.memory_limit = memory_limit_mb * 1024 * 1024  # Convert MB to bytes
        self.document_loader = document_loader

        # These data structures will be local to each process running process_chunk.
        self.inverted_index = defaultdict(list)  # term -> [(doc_id, relative_position)]

        # document_index and term_lexicon repeat across processes
        # it would be nice to make it read only and shared across processes
        self.document_index = defaultdict(list)  # term -> [(doc_id, relative_position)]
        self.term_lexicon = set() 

        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        self.temp_dir = tempfile.mkdtemp() # Create a unique temporary directory for partial files
        self.num_processes = num_processes
        self.elapsed_time = 0 # Calculates the total elapsed time of the indexing process

        available_memory = psutil.virtual_memory().available
        total_memory = psutil.virtual_memory().total

        if available_memory < self.memory_limit:
            raise MemoryError(f"Not enough available memory ({available_memory / (1024 * 1024):.2f} MB) to allocate {self.memory_limit} MB for indexing.")

        if total_memory < self.memory_limit:
            raise MemoryError(f"Total memory ({total_memory / (1024 * 1024):.2f} MB) is less than the requested memory limit ({self.memory_limit} MB).")

        os.makedirs(self.metadata_path, exist_ok=True)

        # TODO: decide if it makes sense
        # -------------------------------------------------------------

        # Those files are in append mode, so we need to remove them if the already exist.
        path_document_index = os.path.join(self.metadata_path, "document_index.jsonl")
        path_term_lexicon = os.path.join(self.metadata_path, "term_lexicon.jsonl")

        if os.path.exists(path_document_index):
            os.remove(path_document_index)
        
        if os.path.exists(path_term_lexicon):
            os.remove(path_term_lexicon)

        # -------------------------------------------------------------


    def _tokenize(self, text):
        """
        Yields (token, position)
        """
        for pos, token in enumerate(text.lower().split()):
            if token not in self.stop_words:
                yield self.stemmer.stem(token), pos

    def build(self):
        """
        Main method to execute the indexing process.
        """
        start_time = time.time()

        with ProcessPoolExecutor(max_workers=self.num_processes) as executor:
            futures = []
            iterator = self.document_loader

            for doc_id, indexable_text in iterator:
                futures.append(executor.submit(self._process_iterator, doc_id, indexable_text))

            for future in futures:
                future.result()

        self._merge_partial_indices()

        end_time = time.time()
        self.elapsed_time = end_time - start_time

        statistics = self.calculate_index_statistics()
        print("\n--- Indexing Statistics ---")
        print(json.dumps(statistics, indent=4))

    def process_query(self, query: str, n: int, ranker: str):
        """Processes a single query and returns the top n results."""
        processed_terms = self._preprocess_query(query)
        relevant_document_ids = self._daat_and(processed_terms)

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
        ranked_results = sorted(scores.items(), reverse=True)

        top = ranked_results[:n]
        return top

    def _process_document(self, doc_id, indexable_text):
        """
        Processes a single document.
        """

        # tokenize text into (token, position)
        tokens = list(self._tokenize(indexable_text))
        self._add_document(doc_id, tokens)


    def _add_document(self, doc_id, title, tokens) -> None:
        self.document_index[doc_id] = title
        for token in tokens:
            # Use a tuple (doc_id, frequency) to store postings
            if not self.inverted_index[token]:
                self.inverted_index[token] = [(doc_id, 1)]
            else:
                for (document_id, frequency) in self.inverted_index[token]:
                    if doc_id == document_id:
                        self.inverted_index[token].remove((document_id, frequency))
                        self.inverted_index[token].append((doc_id, frequency + 1))
                        break
            
            token_present = False
            for (tok, frequency) in self.term_lexicon:
                if tok == token:
                    self.term_lexicon.remove((tok, frequency))
                    self.term_lexicon.add((token, frequency + 1))
                    token_present = True
                    break
            if not token_present:
                self.term_lexicon.add((token, 1))
        

    def _process_document(self, document) -> tuple[str, str, list[str]]:
        """
        Processes a single document: tokenizes, removes stop words, stems.
        """
        doc_id = document['id']
        title = document['title']
        text = f"{document['title']} {document['text']} {' '.join(document['keywords'])}"
        tokens = nltk.tokenize.word_tokenize(text.lower())
        processed_tokens = [self.stemmer.stem(token) for token in tokens if token.isalnum() and token not in self.stop_words]
        return doc_id, title, processed_tokens

    def _dump_partial_index_to_disk(self) -> None:
        """
        Dumps the current in-memory inverted index to disk as a partial JSONL file.
        Each line in the file is a JSON object representing a term and its postings and frequency.
        Terms are sorted alphabetically to enable efficient K-way merging.
        """
        # Unique identifier for each partial index file
        current_partial_index_id = hash(time.time())

        print(f"Process {os.getpid()}: Dumping partial index {current_partial_index_id} to disk...")

        os.makedirs(self.temp_dir, exist_ok=True)
        partial_index_path = os.path.join(self.temp_dir, f"partial_index_{current_partial_index_id}.jsonl")

        with open(partial_index_path, 'w', encoding='utf-8') as f:
            # Sort terms alphabetically for efficient K-way merging later
            sorted_items = sorted(self.inverted_index.items())
            for term, postings in sorted_items:
                # Write each term and its postings and frequency as a separate JSON line
                json_line = json.dumps({"term": term, "postings": postings}) # Deduplicate here
                f.write(json_line + '\n')

        # Clear the local in-memory indices after dumping to free up memory
        self.inverted_index.clear()

        with open(os.path.join(self.metadata_path, "document_index.jsonl"), 'a', encoding='utf-8') as f:
            for doc_id, title in self.document_index.items():
                json_line = json.dumps({"id": doc_id, "title": title})
                f.write(json_line + '\n')
        
        self.document_index.clear()

        with open(os.path.join(self.metadata_path, "term_lexicon.jsonl"), 'a', encoding='utf-8') as f:
            for term, freq in sorted(self.term_lexicon):
                json_line = json.dumps({"term": term, "frequency": freq})
                f.write(json_line + '\n')
        
        self.term_lexicon.clear()

    def _process_iterator(self, iterator) -> None:
        """
        Processes a specific byte range (chunk) of the corpus file.
        This method runs in a separate child process.
        """
        documents_processed_in_chunk = 0

        for doc_id, indexable_text in iterator:
            documents_processed_in_chunk += 1
            self._add_document(doc_id, indexable_text)

            print(f"Process {os.getpid()}: Processed {documents_processed_in_chunk} documents in chunk")

            documents_processed_in_chunk += 1

            # enforce memory limit, (self.num_processes + 1) accounts for the main process
            # This is a rough estimate and may not be precise.
            current_memory_per_chunk = self.get_current_memory_usage() // (self.num_processes + 1)
            if current_memory_per_chunk > self.memory_limit:
                print(f"Process {os.getpid()}: Memory limit exceeded ({current_memory_per_chunk / (1024 * 1024):.2f} MB). Dumping partial index.")
                self.dump_partial_index_to_disk()

        if self.inverted_index:
            self.dump_partial_index_to_disk()

        print(f"Process {os.getpid()}: Finished chunk. Processed {documents_processed_in_chunk} documents.")

    def _merge_partial_indices(self):
        """
        Performs a K-way merge of partial JSONL index files into a single, final JSONL index file.
        This minimizes memory usage during the merge phase.
        """
        print("Merging partial indices using K-way merge...")

        partial_files_paths = sorted([os.path.join(self.temp_dir, f) for f in os.listdir(self.temp_dir) if f.startswith("partial_index_")])
        if not partial_files_paths:
            print("No partial index files found to merge. The corpus might have been empty or processing failed.")
            return

        # Open all partial files for reading
        file_handles = [open(path, 'r', encoding='utf-8') for path in partial_files_paths]
        # Min-heap to store (term, postings, file_handle_index)
        min_heap = []

        # Initialize the heap with the first term from each file
        for i, f_handle in enumerate(file_handles):
            line = f_handle.readline()
            if line:
                data = json.loads(line)
                heapq.heappush(min_heap, (data['term'], data['postings'], i))

        os.makedirs(self.metadata_path, exist_ok=True)
        final_index_path = os.path.join(self.metadata_path, "inverted_index.jsonl")

        with open(final_index_path, 'w', encoding='utf-8') as outfile:
            current_term = None
            current_postings = []

            while min_heap:
                term, postings, file_idx = heapq.heappop(min_heap)

                if current_term is None: # First term
                    current_term = term
                    current_postings.append(postings)
                elif term == current_term: # Same term, combine postings
                    current_postings.append(postings)
                else: # New term, write out the previous one and start new
                    json_line = json.dumps({"term": current_term, "postings": current_postings})
                    outfile.write(json_line + '\n')
                    
                    current_term = term
                    current_postings = [postings] # Start new postings set

                # Read next line from the file that the term came from
                next_line = file_handles[file_idx].readline()
                if next_line:
                    next_data = json.loads(next_line)
                    heapq.heappush(min_heap, (next_data['term'], next_data['postings'], file_idx))
            
            # Write the last term processed in the loop
            if current_term is not None:
                json_line = json.dumps({"term": current_term, "postings": current_postings})
                outfile.write(json_line + '\n')

        # Close all file handles
        for f_handle in file_handles:
            f_handle.close()

        print(f"Merged inverted index saved to {final_index_path}")

        try:
            shutil.rmtree(self.temp_dir)
            print(f"Temporary directory '{self.temp_dir}' cleaned up.")
        except OSError as e:
            print(f"Error removing temporary directory '{self.temp_dir}': {e}")


    def _preprocess_query(self, query):
        """Tokenizes, removes stop words, and stems the query."""
        tokens = nltk.word_tokenize(query.lower())
        processed_tokens = [self.stemmer.stem(token) for token in tokens if token.isalnum() and token not in self.stop_words]
        return processed_tokens

    def _get_postings(self, term):
        """Retrieves the postings list for a given term from the inverted index."""
        return self.inverted_index.get(term, [])

    def _daat_and(self, query_terms):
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

    def _calculate_bm25(self, query_terms, document_ids, k1=1.2, b=0.75) -> dict[str, float]:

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
                    bm25_score = math.log((idf * tf * (k1 + 1)) / denominator)
                    scores[doc_id] += bm25_score
        return scores

    def _rerank(self, pairs):
        """
        Receives a list of pairs (title, document) and returns a sorted list of pairs
        """
        cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2')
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