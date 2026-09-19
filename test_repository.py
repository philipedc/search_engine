from repository import _corpus_loader

generator = _corpus_loader("./corpus/movie_plots.csv")

for _ in range(10):
    doc_id, fields = next(generator)
    print(doc_id, fields)
