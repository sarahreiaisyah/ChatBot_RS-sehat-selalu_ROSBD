import json
import os
import pickle
import numpy as np
from opensearchpy import OpenSearch, helpers
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

DOCUMENTS_FILE = os.path.join(DATA_DIR, "revenue_documents.json")
INDEX_NAME = "rs_revenue_index"
EMBEDDING_DIM = 64

VECTORIZER_FILE = os.path.join(DATA_DIR, "revenue_vectorizer.pkl")
SVD_FILE = os.path.join(DATA_DIR, "revenue_svd.pkl")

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

def pad_vector(vector, target_dim=EMBEDDING_DIM):
    vector = np.array(vector, dtype=float)
    if len(vector) >= target_dim:
        return vector[:target_dim]
    return np.concatenate([vector, np.zeros(target_dim - len(vector))])

def create_index():
    if client.indices.exists(index=INDEX_NAME):
        print(f"Index {INDEX_NAME} sudah ada. Menghapus index lama...")
        client.indices.delete(index=INDEX_NAME)

    index_body = {
        "settings": {
            "index": {
                "knn": True
            }
        },
        "mappings": {
            "properties": {
                "id_transaksi": {"type": "keyword"},
                "id_kunjungan": {"type": "integer"},
                "id_layanan": {"type": "integer"},
                "tanggal_kunjungan": {"type": "date"},
                "bulan": {"type": "keyword"},
                "id_pasien": {"type": "integer"},
                "nama_pasien": {"type": "text"},
                "is_vip": {"type": "boolean"},
                "nama_layanan": {"type": "keyword"},
                "poli": {"type": "keyword"},
                "nama_tim": {"type": "keyword"},
                "id_dokter": {"type": "integer"},
                "nama_dokter": {"type": "keyword"},
                "spesialisasi": {"type": "keyword"},
                "payer": {"type": "keyword"},
                "nama_provider": {"type": "keyword"},
                "status_pembayaran": {"type": "keyword"},
                "metode_pembayaran": {"type": "keyword"},
                "cover": {"type": "boolean"},
                "revenue": {"type": "double"},
                "text": {"type": "text"},
                "embedding": {
                    "type": "knn_vector",
                    "dimension": EMBEDDING_DIM,
                    "method": {
                        "name": "hnsw",
                        "space_type": "cosinesimil",
                        "engine": "lucene"
                    }
                }
            }
        }
    }

    client.indices.create(index=INDEX_NAME, body=index_body)
    print(f"Index {INDEX_NAME} berhasil dibuat.")

def build_embeddings(documents):
    texts = [doc["text"] for doc in documents]

    vectorizer = TfidfVectorizer(max_features=1000, lowercase=True)
    tfidf_matrix = vectorizer.fit_transform(texts)

    max_components = min(
        EMBEDDING_DIM,
        tfidf_matrix.shape[0] - 1,
        tfidf_matrix.shape[1] - 1
    )

    if max_components < 2:
        max_components = 2

    svd = TruncatedSVD(n_components=max_components, random_state=42)
    vectors = svd.fit_transform(tfidf_matrix)

    with open(VECTORIZER_FILE, "wb") as f:
        pickle.dump(vectorizer, f)

    with open(SVD_FILE, "wb") as f:
        pickle.dump(svd, f)

    return vectors

def load_documents():
    with open(DOCUMENTS_FILE, "r", encoding="utf-8") as f:
        documents = json.load(f)

    vectors = build_embeddings(documents)

    actions = []

    for doc, vector in zip(documents, vectors):
        vector = normalize_vector(vector)
        vector = pad_vector(vector)

        doc["embedding"] = vector.astype(float).tolist()

        actions.append({
            "_index": INDEX_NAME,
            "_id": doc["id_transaksi"],
            "_source": doc
        })

    success, failed = helpers.bulk(client, actions, raise_on_error=False)

    print(f"Berhasil load: {success} dokumen")
    print(f"Gagal load: {len(failed)} dokumen")

    if failed:
        print(failed[0])

    client.indices.refresh(index=INDEX_NAME)

def main():
    print("Cek koneksi OpenSearch...")
    info = client.info()
    print(f"Terhubung ke OpenSearch {info['version']['number']}")

    create_index()
    load_documents()

    print("Revenue index selesai dibuat.")

if __name__ == "__main__":
    main()