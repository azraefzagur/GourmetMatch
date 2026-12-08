import joblib
import numpy as np
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

print("Loading model files...")

products = joblib.load("data/products.joblib")

artifacts = joblib.load(
    "models/model_artifacts.joblib"
)

tfidf = joblib.load(
    "models/tfidf_vectorizer.joblib"
)

matrix = load_npz(
    "models/tfidf_matrix.npz"
)

print("\nAll model files loaded successfully!")

print("Total products:", len(products))
print("Matrix shape:", matrix.shape)
print("Total users:", len(artifacts["user_history"]))
print("Hybrid alpha:", artifacts["alpha"])

assert len(products) == matrix.shape[0]

# Test cosine similarity
scores = cosine_similarity(matrix[0], matrix[1])

print("Similarity test:", scores[0][0])

print("\nModel compatibility test passed!")