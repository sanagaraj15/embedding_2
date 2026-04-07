import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

class MultiQuerySearch:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.index = None
        self.data = []

    def build(self, data):
        self.data = data
        embeddings = self.model.encode(data)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(np.array(embeddings))

    def search_multiple(self, queries):
        for query in queries:
            query_vec = self.model.encode([query])
            distances, indices = self.index.search(np.array(query_vec), 2)

            print("\nQuery:", query)
            for idx in indices[0]:
                print("-", self.data[idx])

if __name__ == "__main__":
    data = [
        "AI is the future",
        "Machine learning is important",
        "Cats are pets",
        "Football is a sport"
    ]

    system = MultiQuerySearch()
    system.build(data)

    queries = ["AI", "animals", "sports"]
    system.search_multiple(queries)