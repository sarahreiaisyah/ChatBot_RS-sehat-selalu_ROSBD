import os
import pickle
import numpy as np
from opensearchpy import OpenSearch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

INDEX_NAME = "rs_qa_index"
VECTORIZER_FILE = os.path.join(DATA_DIR, "tfidf_vectorizer.pkl")
SVD_FILE = os.path.join(DATA_DIR, "svd_model.pkl")

client = OpenSearch(
    hosts=[{"host": "localhost", "port": 9200}],
    http_compress=True,
    use_ssl=False,
    verify_certs=False
)

def normalize_vector(vector):
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm

with open(VECTORIZER_FILE, "rb") as f:
    vectorizer = pickle.load(f)

with open(SVD_FILE, "rb") as f:
    svd = pickle.load(f)

question = "pasien dengan biaya layanan paling tinggi"

question_tfidf = vectorizer.transform([question])
question_vector = svd.transform(question_tfidf)[0]
question_vector = normalize_vector(question_vector).astype(float).tolist()

query_body = {
    "size": 5,
    "query": {
        "knn": {
            "embedding": {
                "vector": question_vector,
                "k": 5
            }
        }
    }
}

response = client.search(index=INDEX_NAME, body=query_body)

print("Pertanyaan:", question)
print("\nHasil pencarian:")

for hit in response["hits"]["hits"]:
    source = hit["_source"]
    score = hit["_score"]

    print("=" * 80)
    print("Score:", score)
    print("ID Kunjungan:", source["id_kunjungan"])
    print("Nama Pasien:", source["nama_pasien"])
    print("Provider:", source["nama_provider"])
    print("Status Pembayaran:", source["status_pembayaran"])
    print("Total Biaya:", source["total_biaya"])
    print("Text:", source["text"][:500])