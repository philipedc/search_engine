import argparse
from json import dumps
from os import cpu_count

from inverted_index import InvertedIndex
from repository import _corpus_loader

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inverted Index")
    parser.add_argument(
        "-b", required=False, action="store_true", help="Force build inverted index"
    )
    parser.add_argument(
        "-s", required=False, action="store_true", help="Start web server"
    )
    parser.add_argument(
        "-p", required=False, type=int, default=8080, help="Port to use (default: 8080)"
    )

    parser.add_argument(
        "-c",
        type=str,
        default="./corpus/mini_corpus.jsonl",
        help="Corpus path (default: ./corpus/mini_corpus.jsonl)",
    )

    parser.add_argument(
        "-q", type=str, default=None, help="Queries path (default: ./queries.txt)"
    )
    parser.add_argument(
        "-r",
        type=str,
        choices=["TFIDF", "BM25"],
        default="BM25",
        help="Ranking function (default: BM25)",
    )
    parser.add_argument(
        "-n",
        type=int,
        default=10,
        help="Number of results to return per query (default: 10)",
    )

    # parser.add_argument("-d", type=str, default='./cache', help="Cache directory (default: ./cache)")
    parser.add_argument(
        "-np",
        type=int,
        default=cpu_count(),
        help="Number of processes to use (default: # CPU cores)",
    )
    parser.add_argument(
        "-m", type=int, default=4096, help="Memory limit (MB) (default: 4096 MB)"
    )

    args = parser.parse_args()

    inverted_index = InvertedIndex(
        memory_limit_mb=args.m,
        num_processes=args.np,
        document_loader=_corpus_loader(args.c),
    )

    if args.b:
        inverted_index.build()

    if args.q:
        if not os.path.exists(args.d):
            inverted_index.build()
        for query in open(args.q):
            results = inverted_index.process_query(query.strip(), args.r, args.n)
            for result in results:
                print(dumps(result, indent=4))

    if args.s:
        import uvicorn
        from fastapi import FastAPI

        app = FastAPI()

        @app.get("/search")
        def search(q: str):
            return inverted_index.process_query(q, args.r, args.n)

        uvicorn.run(app, host="0.0.0.0", port=args.p)
