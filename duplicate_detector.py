import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

class DuplicateDetector:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def detect(self, sentences, threshold=0.85):
        embeddings = self.model.encode(sentences)
        sim_matrix = cosine_similarity(embeddings, embeddings)

        print("\nDuplicate Sentences:\n")
        for i in range(len(sentences)):
            for j in range(i + 1, len(sentences)):
                if sim_matrix[i][j] > threshold:
                    print(sentences[i], "<-->", sentences[j], "Score:", round(sim_matrix[i][j], 2))

if __name__ == "__main__":
    sentences = [
        "AI is powerful",
        "Artificial Intelligence is powerful",
        "Dogs are animals",
        "Cats are pets"
    ]

    detector = DuplicateDetector()
    detector.detect(sentences)