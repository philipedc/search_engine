from indexer import Indexer
from processor import QueryProcessor
from json import dumps
import argparse
from os import cpu_count, listdir

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Indexer and Query Processor")
    parser.add_argument("-i", required=False, action='store_true', help="Run indexer to generate metadata")
    parser.add_argument("-c", type=str, default='./corpus/mini_corpus.jsonl', help="Corpus path (default: ./corpus/mini_corpus.jsonl)")

    parser.add_argument("-qp", required=False, action='store_true', help="Run query processor with queries from a file")
    parser.add_argument("-q", type=str, default='./queries.txt', help="Queries path (default: ./queries.txt)")
    parser.add_argument("-r", type=str, choices=["TFIDF", "BM25"], default="TFIDF", help="Ranking function (default: TFIDF)")
    parser.add_argument("-n", type=int, default=10, help="Number of results to return per query (default: 10)")
    
    parser.add_argument("-md", type=str, default='./metadata', help="Metadata directory (default: ./metadata)")
    parser.add_argument("-p", type=int, default=cpu_count(), help="Number of processes to use (default: # CPU cores)")
    parser.add_argument("-m", type=int, default=4096, help="Memory limit (MB) (default: 4096 MB)")
		
    args = parser.parse_args()

    if args.i:
        indexer = Indexer(args.m, args.c, args.md, args.p)
        indexer.run()
        del indexer # release resources
	
    if args.qp:
        processor = QueryProcessor(args.md)
        results = processor.run_queries(args.q, args.r, args.n)
        for result in results:
            print(dumps(result, indent=4))