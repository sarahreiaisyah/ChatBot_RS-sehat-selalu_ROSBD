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

INDEX_NAME = "rs_revenue_chunk_index"
EMBEDDING_DIM = 64

VECTORIZER_FILE = os.path.join(DATA_DIR, "revenue_chunk_vectorizer.pkl")
SVD_FILE = os.path.join(DATA_DIR, "revenue_chunk_svd.pkl")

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


def create_revenue_chunks(documents):
    chunks = []

    for doc in documents:
        revenue = int(float(doc.get("revenue", 0)))

        chunk_text = (
            f"Layanan {doc.get('nama_layanan')} menghasilkan revenue Rp{revenue:,} "
            f"pada bulan {doc.get('bulan')} di {doc.get('poli')}. "
            f"Dokter yang menangani adalah {doc.get('nama_dokter')} "
            f"dengan spesialisasi {doc.get('spesialisasi')}. "
            f"Payer pembayaran adalah {doc.get('payer')}. "
            f"Status pembayaran adalah {doc.get('status_pembayaran')}. "
            f"Layanan ini {'dicover' if doc.get('cover') else 'tidak dicover'} oleh payer."
        )

        chunk = {
            "chunk_id": f"revenue_{doc.get('id_transaksi')}",
            "chunk_type": "revenue_transaction",
            "id_transaksi": doc.get("id_transaksi"),
            "id_kunjungan": doc.get("id_kunjungan"),
            "id_layanan": doc.get("id_layanan"),
            "tanggal_kunjungan": doc.get("tanggal_kunjungan"),
            "bulan": doc.get("bulan"),
            "id_pasien": doc.get("id_pasien"),
            "nama_pasien": doc.get("nama_pasien"),
            "is_vip": doc.get("is_vip"),
            "nama_layanan": doc.get("nama_layanan"),
            "poli": doc.get("poli"),
            "nama_tim": doc.get("nama_tim"),
            "id_dokter": doc.get("id_dokter"),
            "nama_dokter": doc.get("nama_dokter"),
            "spesialisasi": doc.get("spesialisasi"),
            "payer": doc.get("payer"),
            "status_pembayaran": doc.get("status_pembayaran"),
            "metode_pembayaran": doc.get("metode_pembayaran"),
            "cover": doc.get("cover"),
            "revenue": doc.get("revenue"),
            "chunk_text": chunk_text
        }

        chunks.append(chunk)

    return chunks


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
                "chunk_id": {"type": "keyword"},
                "chunk_type": {"type": "keyword"},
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
                "status_pembayaran": {"type": "keyword"},
                "metode_pembayaran": {"type": "keyword"},
                "cover": {"type": "boolean"},
                "revenue": {"type": "double"},
                "chunk_text": {"type": "text"},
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


def build_embeddings(chunks):
    texts = [chunk["chunk_text"] for chunk in chunks]

    vectorizer = TfidfVectorizer(
        max_features=1000,
        lowercase=True
    )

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

    print("Model revenue chunk vectorizer dan SVD berhasil disimpan.")

    return vectors


def load_chunks(chunks, vectors):
    actions = []

    for chunk, vector in zip(chunks, vectors):
        vector = normalize_vector(vector)
        vector = pad_vector(vector)

        chunk["embedding"] = vector.astype(float).tolist()

        actions.append({
            "_index": INDEX_NAME,
            "_id": chunk["chunk_id"],
            "_source": chunk
        })

    success, failed = helpers.bulk(client, actions, raise_on_error=False)

    print(f"Berhasil load: {success} revenue chunks")
    print(f"Gagal load: {len(failed)} revenue chunks")

    if failed:
        print(failed[0])

    client.indices.refresh(index=INDEX_NAME)


def main():
    print("Cek koneksi OpenSearch...")
    info = client.info()
    print(f"Terhubung ke OpenSearch {info['version']['number']}")

    with open(DOCUMENTS_FILE, "r", encoding="utf-8") as f:
        documents = json.load(f)

    chunks = create_revenue_chunks(documents)

    print(f"Jumlah revenue document: {len(documents)}")
    print(f"Jumlah revenue chunk: {len(chunks)}")

    create_index()
    vectors = build_embeddings(chunks)
    load_chunks(chunks, vectors)

    print("Revenue chunk index selesai dibuat.")


if __name__ == "__main__":
    main()