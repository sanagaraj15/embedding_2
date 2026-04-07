import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

class DocumentRetriever:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.index = None
        self.documents = []

    def build(self, documents):
        self.documents = documents
        embeddings = self.model.encode(documents)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(np.array(embeddings))

    def search(self, query, k=3):
        query_vector = self.model.encode([query])
        distances, indices = self.index.search(np.array(query_vector), k)

        print("\nQuery:", query)
        for i, idx in enumerate(indices[0]):
            print(f"{i+1}. {self.documents[idx]}")

if __name__ == "__main__":
    docs = [
        "AI is transforming industries",
        "Machine learning is powerful",
        "Dogs are friendly animals",
        "Football is a sport",
        "NLP is used in chatbots"
    ]

    system = DocumentRetriever()
    system.build(docs)

    system.search("What is AI?")