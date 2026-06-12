import json
import os
import numpy as np
from opensearchpy import OpenSearch, helpers
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import pickle

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DOCUMENTS_FILE = os.path.join(DATA_DIR, "rs_documents.json")

INDEX_NAME = "rs_qa_index"
EMBEDDING_DIM = 64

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

def create_index():
    if client.indices.exists(index=INDEX_NAME):
        print(f"Index '{INDEX_NAME}' sudah ada. Menghapus index lama...")
        client.indices.delete(index=INDEX_NAME)

    index_body = {
        "settings": {
            "index": {
                "knn": True
            }
        },
        "mappings": {
            "properties": {
                "id_kunjungan": {"type": "integer"},
                "tanggal_kunjungan": {"type": "keyword"},
                "id_pasien": {"type": "integer"},
                "nama_pasien": {"type": "text"},
                "is_vip": {"type": "boolean"},
                "id_asuransi": {"type": "integer"},
                "nama_provider": {"type": "keyword"},
                "nama_tim": {"type": "keyword"},
                "status_pembayaran": {"type": "keyword"},
                "metode_pembayaran": {"type": "keyword"},
                "total_biaya": {"type": "double"},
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
    print(f"Index '{INDEX_NAME}' berhasil dibuat.")

def build_embeddings(documents):
    texts = [doc["text"] for doc in documents]

    print("Membuat TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(
        max_features=1000,
        lowercase=True
    )

    tfidf_matrix = vectorizer.fit_transform(texts)

    print(f"Mengubah TF-IDF menjadi vector {EMBEDDING_DIM} dimensi dengan TruncatedSVD...")
    svd = TruncatedSVD(n_components=EMBEDDING_DIM, random_state=42)
    dense_vectors = svd.fit_transform(tfidf_matrix)

    with open(VECTORIZER_FILE, "wb") as f:
        pickle.dump(vectorizer, f)

    with open(SVD_FILE, "wb") as f:
        pickle.dump(svd, f)

    print("Model TF-IDF dan SVD disimpan ke folder data.")

    return dense_vectors

def load_documents():
    with open(DOCUMENTS_FILE, "r", encoding="utf-8") as f:
        documents = json.load(f)

    vectors = build_embeddings(documents)

    actions = []

    for doc, vector in zip(documents, vectors):
        vector = normalize_vector(vector)
        doc["embedding"] = vector.astype(float).tolist()

        action = {
            "_index": INDEX_NAME,
            "_id": doc["id_kunjungan"],
            "_source": doc
        }

        actions.append(action)

    print(f"Memasukkan {len(actions)} dokumen ke OpenSearch...")
    success, failed = helpers.bulk(client, actions, raise_on_error=False)

    print(f"Berhasil load: {success} dokumen")
    print(f"Gagal load: {len(failed)} dokumen")

    if failed:
        print("Contoh error:")
        print(failed[0])

def main():
    print("Cek koneksi OpenSearch...")
    info = client.info()
    print(f"Terhubung ke OpenSearch: {info['version']['distribution']} {info['version']['number']}")

    create_index()
    load_documents()

    client.indices.refresh(index=INDEX_NAME)
    print("Index sudah direfresh.")
    print("Lapis 3 selesai: data berhasil masuk ke OpenSearch.")

if __name__ == "__main__":
    main()