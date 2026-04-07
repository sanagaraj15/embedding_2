import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

class SemanticClassifier:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def classify(self, text, categories):
        category_names = list(categories.keys())
        category_sentences = list(categories.values())

        category_embeddings = self.model.encode(category_sentences)
        text_embedding = self.model.encode([text])

        scores = cosine_similarity(text_embedding, category_embeddings)[0]
        best_idx = np.argmax(scores)

        print("\nInput:", text)
        print("Predicted Category:", category_names[best_idx])

if __name__ == "__main__":
    categories = {
        "AI": "Artificial Intelligence and machine learning",
        "Animals": "Dogs and cats are animals",
        "Sports": "Football and cricket games"
    }

    classifier = SemanticClassifier()
    classifier.classify("Deep learning models", categories)