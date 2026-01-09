from inverted_index import InvertedIndex
from json import dumps
import argparse
from os import cpu_count

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inverted Index")
    parser.add_argument("-b", required=False, action='store_true', help="Force build inverted index")
    parser.add_argument("-s", required=False, action='store_true', help="Start web server")
    parser.add_argument("-p", required=False, type=int, default=8080, help="Port to use (default: 8080)")

    parser.add_argument("-c", type=str, default='./corpus/mini_corpus.jsonl', help="Corpus path (default: ./corpus/mini_corpus.jsonl)")

    parser.add_argument("-q", type=str, default=None, help="Queries path (default: ./queries.txt)")
    parser.add_argument("-r", type=str, choices=["TFIDF", "BM25"], default="BM25", help="Ranking function (default: BM25)")
    parser.add_argument("-n", type=int, default=10, help="Number of results to return per query (default: 10)")
    
    # parser.add_argument("-d", type=str, default='./cache', help="Cache directory (default: ./cache)")
    parser.add_argument("-np", type=int, default=cpu_count(), help="Number of processes to use (default: # CPU cores)")
    parser.add_argument("-m", type=int, default=4096, help="Memory limit (MB) (default: 4096 MB)")
		
    args = parser.parse_args()

    inverted_index = InvertedIndex(memory_limit_mb=args.m, num_processes=args.np, document_loader=_file_corpus_loader(args.c))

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


    # corpus look like this:
    # Release Year,Title,Origin/Ethnicity,Director,Cast,Genre,Wiki Page,Plot
    # 1901,Kansas Saloon Smashers,American,Unknown,,unknown,https://en.wikipedia.org/wiki/Kansas_Saloon_Smashers,"A bartender is working at a saloon, serving drinks to customers. After he fills a stereotypically Irish man's bucket with beer, Carrie Nation and her followers burst inside. They assault the Irish man, pulling his hat over his eyes and then dumping the beer over his head. The group then begin wrecking the bar, smashing the fixtures, mirrors, and breaking the cash register. The bartender then sprays seltzer water in Nation's face before a group of policemen appear and order everybody to leave.[1]"
    # 1901,Love by the Light of the Moon,American,Unknown,,unknown,https://en.wikipedia.org/wiki/Love_by_the_Light_of_the_Moon,"The moon, painted with a smiling face hangs over a park at night. A young couple walking past a fence learn on a railing and look up. The moon smiles. They embrace, and the moon's smile gets bigger. They then sit down on a bench by a tree. The moon's view is blocked, causing him to frown. In the last scene, the man fans the woman with his hat because the moon has left the sky and is perched over her shoulder to see everything better."
    def _file_corpus_loader(corpus_path):
        """
        Yields (doc_id, fields)
        """
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)

            for doc_id, fields in enumerate(reader):
                yield doc_id, fields
