import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

class DynamicVectorDB:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.index = None
        self.data = []

    def initialize(self, initial_data):
        self.data = initial_data
        embeddings = self.model.encode(initial_data)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(np.array(embeddings))

    def add_data(self, new_sentences):
        new_embeddings = self.model.encode(new_sentences)
        self.index.add(np.array(new_embeddings))
        self.data.extend(new_sentences)

    def search(self, query):
        query_vec = self.model.encode([query])
        distances, indices = self.index.search(np.array(query_vec), 3)

        print("\nQuery:", query)
        for idx in indices[0]:
            print("-", self.data[idx])

if __name__ == "__main__":
    system = DynamicVectorDB()

    initial = [
        "AI is powerful",
        "Dogs are loyal"
    ]

    system.initialize(initial)

    system.add_data([
        "Machine learning is part of AI",
        "Cats are cute"
    ])

    system.search("What is AI?")