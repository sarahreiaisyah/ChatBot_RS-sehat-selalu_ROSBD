import os
import json
import pickle
import numpy as np
import pandas as pd
from opensearchpy import OpenSearch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(DATA_DIR, "chunk_models")

MANIFEST_FILE = os.path.join(MODEL_DIR, "chunk_manifest.json")
OUTPUT_FILE = os.path.join(DATA_DIR, "chunking_evaluation.csv")

EMBEDDING_DIM = 64
TOP_K = 5

client = OpenSearch(
    hosts=[{"host": "localhost", "port": 9200}],
    http_compress=True,
    use_ssl=False,
    verify_certs=False
)

TEST_QUESTIONS = [
    {
        "question": "pasien dengan biaya layanan paling tinggi",
        "expected_keywords": ["biaya", "total", "layanan"]
    },
    {
        "question": "kunjungan yang pembayarannya belum lunas",
        "expected_keywords": ["belum lunas", "status pembayaran"]
    },
    {
        "question": "layanan yang tidak dicover asuransi",
        "expected_keywords": ["tidak dicover", "layanan", "asuransi"]
    },
    {
        "question": "pasien VIP dengan provider BPJS",
        "expected_keywords": ["vip", "bpjs", "provider"]
    },
    {
        "question": "dokter spesialis bedah menangani kunjungan",
        "expected_keywords": ["dokter", "bedah", "kunjungan"]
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

def question_to_vector(question, vectorizer, svd):
    question_tfidf = vectorizer.transform([question])
    question_vector = svd.transform(question_tfidf)[0]
    question_vector = normalize_vector(question_vector)
    question_vector = pad_vector(question_vector, EMBEDDING_DIM)
    return question_vector.astype(float).tolist()

def search_index(index_name, question, vectorizer, svd):
    query_vector = question_to_vector(question, vectorizer, svd)

    query_body = {
        "size": TOP_K,
        "query": {
            "knn": {
                "embedding": {
                    "vector": query_vector,
                    "k": TOP_K
                }
            }
        }
    }

    response = client.search(index=index_name, body=query_body)
    return response["hits"]["hits"]

def calculate_keyword_coverage(results, expected_keywords):
    combined_text = " ".join([
        hit["_source"].get("chunk_text", "") + " " + hit["_source"].get("full_text", "")
        for hit in results
    ]).lower()

    matched = 0

    for keyword in expected_keywords:
        if keyword.lower() in combined_text:
            matched += 1

    if not expected_keywords:
        return 0

    return matched / len(expected_keywords)

def get_avg_chunk_length(results):
    lengths = []

    for hit in results:
        text = hit["_source"].get("chunk_text", "")
        lengths.append(len(text.split()))

    if not lengths:
        return 0

    return sum(lengths) / len(lengths)

def main():
    with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    evaluation_rows = []

    for item in manifest:
        strategy_name = item["strategy_name"]
        index_name = item["index_name"]

        print("=" * 80)
        print(f"Evaluasi strategi: {strategy_name}")

        with open(item["vectorizer_file"], "rb") as f:
            vectorizer = pickle.load(f)

        with open(item["svd_file"], "rb") as f:
            svd = pickle.load(f)

        for test in TEST_QUESTIONS:
            question = test["question"]
            expected_keywords = test["expected_keywords"]

            results = search_index(index_name, question, vectorizer, svd)

            scores = [hit["_score"] for hit in results]
            avg_score = sum(scores) / len(scores) if scores else 0

            keyword_coverage = calculate_keyword_coverage(results, expected_keywords)
            avg_chunk_length = get_avg_chunk_length(results)

            top_result = results[0]["_source"] if results else {}

            evaluation_rows.append({
                "strategy_name": strategy_name,
                "index_name": index_name,
                "question": question,
                "keyword_coverage": keyword_coverage,
                "avg_score": avg_score,
                "avg_chunk_length": avg_chunk_length,
                "total_chunks": item["total_chunks"],
                "top_id_kunjungan": top_result.get("id_kunjungan"),
                "top_nama_pasien": top_result.get("nama_pasien"),
                "top_total_biaya": top_result.get("total_biaya"),
                "top_chunk_text": top_result.get("chunk_text")
            })

            print(f"Question: {question}")
            print(f"Keyword coverage: {keyword_coverage:.2f}")
            print(f"Avg score: {avg_score:.4f}")

    df = pd.DataFrame(evaluation_rows)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    summary = df.groupby("strategy_name").agg({
        "keyword_coverage": "mean",
        "avg_score": "mean",
        "avg_chunk_length": "mean",
        "total_chunks": "max"
    }).reset_index()

    summary = summary.sort_values(
        by=["keyword_coverage", "avg_score"],
        ascending=False
    )

    print("\n" + "=" * 80)
    print("RINGKASAN HASIL EVALUASI")
    print(summary)

    best = summary.iloc[0]

    print("\nStrategi terbaik berdasarkan keyword coverage dan avg score:")
    print(f"Strategi: {best['strategy_name']}")
    print(f"Keyword coverage rata-rata: {best['keyword_coverage']:.2f}")
    print(f"Avg score rata-rata: {best['avg_score']:.4f}")
    print(f"Rata-rata panjang chunk: {best['avg_chunk_length']:.2f} kata")

    print(f"\nHasil detail disimpan ke: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()