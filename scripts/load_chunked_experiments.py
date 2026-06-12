import json
import os
import re
import pickle
import numpy as np
from opensearchpy import OpenSearch, helpers
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(DATA_DIR, "chunk_models")

DOCUMENTS_FILE = os.path.join(DATA_DIR, "rs_documents.json")
MANIFEST_FILE = os.path.join(MODEL_DIR, "chunk_manifest.json")

EMBEDDING_DIM = 64

os.makedirs(MODEL_DIR, exist_ok=True)

client = OpenSearch(
    hosts=[{"host": "localhost", "port": 9200}],
    http_compress=True,
    use_ssl=False,
    verify_certs=False
)

CHUNK_CONFIGS = [
    {
        "name": "full_doc",
        "type": "full"
    },
    {
        "name": "sentence_2_1",
        "type": "sentence",
        "sentences_per_chunk": 2,
        "overlap_sentences": 1
    },
    {
        "name": "word_60_15",
        "type": "word",
        "chunk_size": 60,
        "overlap": 15
    },
    {
        "name": "word_100_20",
        "type": "word",
        "chunk_size": 100,
        "overlap": 20
    },
    {
        "name": "word_140_30",
        "type": "word",
        "chunk_size": 140,
        "overlap": 30
    }
]

def normalize_vector(vector):
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm

def pad_vector(vector, target_dim=EMBEDDING_DIM):
    vector = np.array(vector, dtype=float)

    if len(vector) >= target_dim:
        return vector[:target_dim]

    padding = np.zeros(target_dim - len(vector))
    return np.concatenate([vector, padding])

def split_sentences(text):
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip()]

def chunk_by_sentence(text, sentences_per_chunk=2, overlap_sentences=1):
    sentences = split_sentences(text)

    if len(sentences) <= sentences_per_chunk:
        return [text]

    chunks = []
    step = max(1, sentences_per_chunk - overlap_sentences)

    for i in range(0, len(sentences), step):
        chunk_sentences = sentences[i:i + sentences_per_chunk]
        if chunk_sentences:
            chunks.append(" ".join(chunk_sentences))

        if i + sentences_per_chunk >= len(sentences):
            break

    return chunks

def chunk_by_words(text, chunk_size=100, overlap=20):
    words = text.split()

    if len(words) <= chunk_size:
        return [text]

    chunks = []
    step = max(1, chunk_size - overlap)

    for i in range(0, len(words), step):
        chunk_words = words[i:i + chunk_size]
        if chunk_words:
            chunks.append(" ".join(chunk_words))

        if i + chunk_size >= len(words):
            break

    return chunks

def create_chunks(documents, config):
    all_chunks = []

    for doc in documents:
        text = doc["text"]

        if config["type"] == "full":
            chunks = [text]

        elif config["type"] == "sentence":
            chunks = chunk_by_sentence(
                text,
                sentences_per_chunk=config["sentences_per_chunk"],
                overlap_sentences=config["overlap_sentences"]
            )

        elif config["type"] == "word":
            chunks = chunk_by_words(
                text,
                chunk_size=config["chunk_size"],
                overlap=config["overlap"]
            )

        else:
            raise ValueError(f"Unknown chunk type: {config['type']}")

        total_chunks = len(chunks)

        for idx, chunk_text in enumerate(chunks, start=1):
            chunk_doc = {
                "chunk_id": f"{doc['id_kunjungan']}_{config['name']}_{idx}",
                "chunk_index": idx,
                "total_chunks": total_chunks,
                "chunk_strategy": config["name"],
                "id_kunjungan": doc["id_kunjungan"],
                "tanggal_kunjungan": doc.get("tanggal_kunjungan"),
                "id_pasien": doc.get("id_pasien"),
                "nama_pasien": doc.get("nama_pasien"),
                "is_vip": doc.get("is_vip"),
                "id_asuransi": doc.get("id_asuransi"),
                "nama_provider": doc.get("nama_provider"),
                "nama_tim": doc.get("nama_tim"),
                "status_pembayaran": doc.get("status_pembayaran"),
                "metode_pembayaran": doc.get("metode_pembayaran"),
                "total_biaya": doc.get("total_biaya"),
                "dokter": doc.get("dokter", []),
                "layanan": doc.get("layanan", []),
                "full_text": doc["text"],
                "chunk_text": chunk_text
            }

            all_chunks.append(chunk_doc)

    return all_chunks

def create_index(index_name):
    if client.indices.exists(index=index_name):
        print(f"Index {index_name} sudah ada. Menghapus index lama...")
        client.indices.delete(index=index_name)

    index_body = {
        "settings": {
            "index": {
                "knn": True
            }
        },
        "mappings": {
            "properties": {
                "chunk_id": {"type": "keyword"},
                "chunk_index": {"type": "integer"},
                "total_chunks": {"type": "integer"},
                "chunk_strategy": {"type": "keyword"},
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
                "full_text": {"type": "text"},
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

    client.indices.create(index=index_name, body=index_body)
    print(f"Index {index_name} berhasil dibuat.")

def build_vectors(chunks, index_name):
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

    vectorizer_file = os.path.join(MODEL_DIR, f"{index_name}_vectorizer.pkl")
    svd_file = os.path.join(MODEL_DIR, f"{index_name}_svd.pkl")

    with open(vectorizer_file, "wb") as f:
        pickle.dump(vectorizer, f)

    with open(svd_file, "wb") as f:
        pickle.dump(svd, f)

    return vectors, vectorizer_file, svd_file, max_components

def load_chunks_to_index(chunks, vectors, index_name):
    actions = []

    for chunk, vector in zip(chunks, vectors):
        vector = normalize_vector(vector)
        vector = pad_vector(vector, EMBEDDING_DIM)

        chunk["embedding"] = vector.astype(float).tolist()

        action = {
            "_index": index_name,
            "_id": chunk["chunk_id"],
            "_source": chunk
        }

        actions.append(action)

    success, failed = helpers.bulk(client, actions, raise_on_error=False)

    print(f"Berhasil load ke {index_name}: {success} chunks")
    print(f"Gagal load: {len(failed)} chunks")

    if failed:
        print("Contoh error:")
        print(failed[0])

    client.indices.refresh(index=index_name)

def main():
    print("Cek koneksi OpenSearch...")
    info = client.info()
    print(f"Terhubung ke OpenSearch {info['version']['number']}")

    with open(DOCUMENTS_FILE, "r", encoding="utf-8") as f:
        documents = json.load(f)

    manifest = []

    for config in CHUNK_CONFIGS:
        strategy_name = config["name"]
        index_name = f"rs_qa_{strategy_name}"

        print("=" * 80)
        print(f"Memproses strategi chunking: {strategy_name}")

        chunks = create_chunks(documents, config)
        print(f"Jumlah chunk dibuat: {len(chunks)}")

        create_index(index_name)

        vectors, vectorizer_file, svd_file, actual_dim = build_vectors(chunks, index_name)

        load_chunks_to_index(chunks, vectors, index_name)

        manifest.append({
            "strategy_name": strategy_name,
            "index_name": index_name,
            "total_chunks": len(chunks),
            "embedding_dim": EMBEDDING_DIM,
            "actual_svd_dim": actual_dim,
            "vectorizer_file": vectorizer_file,
            "svd_file": svd_file,
            "config": config
        })

    with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("Semua strategi chunking selesai dibuat dan dimasukkan ke OpenSearch.")
    print(f"Manifest disimpan di: {MANIFEST_FILE}")

if __name__ == "__main__":
    main()