# By Sarah Rei Aisyah
import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
from opensearchpy import OpenSearch

# Konfigurasi Path dan Index
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

REVENUE_INDEX = "rs_revenue_index"
REVENUE_CHUNK_INDEX = "rs_revenue_chunk_index"

EMBEDDING_DIM = 64

REVENUE_CHUNK_VECTORIZER_FILE = os.path.join(
    DATA_DIR, "revenue_chunk_vectorizer.pkl"
)
REVENUE_CHUNK_SVD_FILE = os.path.join(
    DATA_DIR, "revenue_chunk_svd.pkl"
)

# Koneksi OpenSearch
client = OpenSearch(
    hosts=[{"host": "localhost", "port": 9200}],
    http_compress=True,
    use_ssl=False,
    verify_certs=False
)

# Helper Function
def format_rupiah(value):
    try:
        return f"Rp{int(value):,}".replace(",", ".")
    except Exception:
        return value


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


@st.cache_resource
def load_revenue_chunk_models():
    with open(REVENUE_CHUNK_VECTORIZER_FILE, "rb") as f:
        vectorizer = pickle.load(f)

    with open(REVENUE_CHUNK_SVD_FILE, "rb") as f:
        svd = pickle.load(f)

    return vectorizer, svd


def revenue_question_to_vector(question):
    vectorizer, svd = load_revenue_chunk_models()

    question_tfidf = vectorizer.transform([question])
    question_vector = svd.transform(question_tfidf)[0]
    question_vector = normalize_vector(question_vector)
    question_vector = pad_vector(question_vector, EMBEDDING_DIM)

    return question_vector.astype(float).tolist()

# OpenSearch Aggregation Query
def run_total_revenue():
    query = {
        "size": 0,
        "aggs": {
            "total_revenue": {"sum": {"field": "revenue"}},
            "jumlah_transaksi": {"value_count": {"field": "id_transaksi"}},
            "avg_revenue": {"avg": {"field": "revenue"}},
            "max_revenue": {"max": {"field": "revenue"}},
            "min_revenue": {"min": {"field": "revenue"}}
        }
    }

    response = client.search(index=REVENUE_INDEX, body=query)
    aggs = response["aggregations"]

    return {
        "total_revenue": aggs["total_revenue"]["value"],
        "jumlah_transaksi": aggs["jumlah_transaksi"]["value"],
        "avg_revenue": aggs["avg_revenue"]["value"],
        "max_revenue": aggs["max_revenue"]["value"],
        "min_revenue": aggs["min_revenue"]["value"]
    }


def run_agg(field, size=10, order_direction="desc"):
    query = {
        "size": 0,
        "aggs": {
            "result": {
                "terms": {
                    "field": field,
                    "size": size,
                    "order": {
                        "total_revenue": order_direction
                    }
                },
                "aggs": {
                    "total_revenue": {"sum": {"field": "revenue"}},
                    "jumlah_transaksi": {"value_count": {"field": "id_transaksi"}},
                    "avg_revenue": {"avg": {"field": "revenue"}}
                }
            }
        }
    }

    response = client.search(index=REVENUE_INDEX, body=query)
    buckets = response["aggregations"]["result"]["buckets"]

    rows = []

    for b in buckets:
        rows.append({
            "kategori": b["key"],
            "total_revenue": b["total_revenue"]["value"],
            "jumlah_transaksi": b["jumlah_transaksi"]["value"],
            "avg_revenue": b["avg_revenue"]["value"]
        })

    return pd.DataFrame(rows)


def run_revenue_trend():
    query = {
        "size": 0,
        "aggs": {
            "trend": {
                "terms": {
                    "field": "bulan",
                    "size": 24,
                    "order": {"_key": "asc"}
                },
                "aggs": {
                    "total_revenue": {"sum": {"field": "revenue"}},
                    "jumlah_transaksi": {"value_count": {"field": "id_transaksi"}}
                }
            }
        }
    }

    response = client.search(index=REVENUE_INDEX, body=query)
    buckets = response["aggregations"]["trend"]["buckets"]

    rows = []

    for b in buckets:
        rows.append({
            "bulan": b["key"],
            "total_revenue": b["total_revenue"]["value"],
            "jumlah_transaksi": b["jumlah_transaksi"]["value"]
        })

    return pd.DataFrame(rows)


def run_top_transactions(size=10, order_direction="desc"):
    query = {
        "size": size,
        "sort": [
            {"revenue": {"order": order_direction}}
        ],
        "_source": [
            "id_transaksi",
            "id_kunjungan",
            "tanggal_kunjungan",
            "nama_pasien",
            "nama_layanan",
            "poli",
            "nama_dokter",
            "payer",
            "status_pembayaran",
            "revenue"
        ]
    }

    response = client.search(index=REVENUE_INDEX, body=query)

    rows = []

    for hit in response["hits"]["hits"]:
        s = hit["_source"]
        rows.append({
            "id_transaksi": s.get("id_transaksi"),
            "id_kunjungan": s.get("id_kunjungan"),
            "tanggal": s.get("tanggal_kunjungan"),
            "pasien": s.get("nama_pasien"),
            "layanan": s.get("nama_layanan"),
            "poli": s.get("poli"),
            "dokter": s.get("nama_dokter"),
            "payer": s.get("payer"),
            "status": s.get("status_pembayaran"),
            "revenue": s.get("revenue")
        })

    return pd.DataFrame(rows)

# Semantic Search Revenue Chunk
def search_revenue_chunks(question, top_k=5):
    query_vector = revenue_question_to_vector(question)

    query_body = {
        "size": top_k,
        "query": {
            "knn": {
                "embedding": {
                    "vector": query_vector,
                    "k": top_k
                }
            }
        }
    }

    response = client.search(index=REVENUE_CHUNK_INDEX, body=query_body)
    return response["hits"]["hits"]

# Intent Detection
def detect_intent(question):
    q = question.lower()

    if "trend" in q or "bulanan" in q or "bulan" in q or "waktu" in q:
        return "trend"

    if "layanan" in q or "service" in q or "profitable" in q:
        return "layanan"

    if "poli" in q or "departemen" in q or "department" in q:
        return "poli"

    if "dokter" in q or "doctor" in q:
        return "dokter"

    if (
        "payer" in q or
        "asuransi" in q or
        "bpjs" in q or
        "provider" in q or
        "penanggung" in q
    ):
        return "payer"

    if (
        "total" in q or
        "semua" in q or
        "pendapatan" in q or
        "revenue" in q or
        "omzet" in q
    ):
        return "total"

    return "semantic_revenue"

def detect_rank_direction(question):
    q = question.lower()

    low_keywords = [
        "terendah",
        "paling rendah",
        "rendah",
        "terkecil",
        "paling kecil",
        "paling sedikit",
        "least",
        "lowest",
        "minimum",
        "min"
    ]

    high_keywords = [
        "tertinggi",
        "paling tinggi",
        "terbesar",
        "paling besar",
        "terbanyak",
        "paling banyak",
        "profitable",
        "paling profitable",
        "highest",
        "top",
        "maximum",
        "max"
    ]

    for keyword in low_keywords:
        if keyword in q:
            return "lowest"

    for keyword in high_keywords:
        if keyword in q:
            return "highest"

    return "highest"

def get_rank_config(question):
    rank_direction = detect_rank_direction(question)
    order_direction = "asc" if rank_direction == "lowest" else "desc"
    rank_label = "terendah" if rank_direction == "lowest" else "tertinggi"

    return rank_direction, order_direction, rank_label

# Tampilan Streamlit
st.set_page_config(
    page_title="Hospital Revenue QA Chatbot",
    layout="wide"
)

st.title("Hospital Revenue QA Chatbot")
st.caption("Revenue Analytics berbasis OpenSearch")

st.markdown(
    """
    Sistem ini digunakan untuk menganalisis pendapatan RumahSakit Sehat Selalu.
    Chatbot dapat menjawab pertanyaan terkait **total revenue**, **revenue per layanan**,
    **revenue per poli**, **revenue per dokter**, **revenue per payer**, layanan paling profitable,
    dan revenue trend.
    """
)

# Sidebar
with st.sidebar:
    st.header("Pengaturan")

    top_n = st.slider(
        "Top N hasil analytics",
        min_value=3,
        max_value=20,
        value=10
    )

    top_k_semantic = st.slider(
        "Top K semantic search",
        min_value=1,
        max_value=10,
        value=5
    )

    st.markdown("---")
    st.markdown("### Contoh Pertanyaan")
    st.markdown("- total revenue rumah sakit berapa?")
    st.markdown("- layanan apa yang paling profitable?")
    st.markdown("- layanan apa yang revenue-nya paling rendah?")
    st.markdown("- poli mana yang menghasilkan revenue tertinggi?")
    st.markdown("- poli apa yang paling rendah revenue-nya?")
    st.markdown("- dokter dengan revenue tertinggi siapa?")
    st.markdown("- payer paling besar kontribusinya siapa?")
    st.markdown("- bagaimana revenue trend per bulan?")
    st.markdown("- layanan tidak dicover dengan revenue tinggi")

# Tabs
tab1, tab2, tab3 = st.tabs([
    "Revenue Dashboard",
    "Ask Revenue Chatbot",
    "Semantic Revenue Search"
])

# Tab 1: Revenue Dashboard
with tab1:
    st.subheader("Revenue Overview")

    try:
        total = run_total_revenue()

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Revenue", format_rupiah(total["total_revenue"]))
        col2.metric("Jumlah Transaksi", int(total["jumlah_transaksi"]))
        col3.metric("Avg Revenue / Transaksi", format_rupiah(total["avg_revenue"]))

        col4, col5 = st.columns(2)
        col4.metric("Revenue Tertinggi / Transaksi", format_rupiah(total["max_revenue"]))
        col5.metric("Revenue Terendah / Transaksi", format_rupiah(total["min_revenue"]))

        st.markdown("---")

        st.markdown("## Revenue per Layanan")
        df_layanan = run_agg("nama_layanan", size=top_n, order_direction="desc")
        st.dataframe(df_layanan, use_container_width=True)
        if not df_layanan.empty:
            st.bar_chart(df_layanan.set_index("kategori")["total_revenue"])

        st.markdown("## Revenue per Poli")
        df_poli = run_agg("poli", size=top_n, order_direction="desc")
        st.dataframe(df_poli, use_container_width=True)
        if not df_poli.empty:
            st.bar_chart(df_poli.set_index("kategori")["total_revenue"])

        st.markdown("## Revenue per Payer")
        df_payer = run_agg("payer", size=top_n, order_direction="desc")
        st.dataframe(df_payer, use_container_width=True)
        if not df_payer.empty:
            st.bar_chart(df_payer.set_index("kategori")["total_revenue"])

        st.markdown("## Top Revenue per Dokter")
        df_dokter = run_agg("nama_dokter", size=top_n, order_direction="desc")
        st.dataframe(df_dokter, use_container_width=True)

        st.markdown("## Revenue Trend")
        df_trend = run_revenue_trend()
        st.dataframe(df_trend, use_container_width=True)
        if not df_trend.empty:
            st.line_chart(df_trend.set_index("bulan")["total_revenue"])

        st.markdown("## Top Transaksi Revenue")
        df_top_transaksi = run_top_transactions(size=top_n, order_direction="desc")
        st.dataframe(df_top_transaksi, use_container_width=True)

    except Exception as e:
        st.error("Gagal memuat dashboard revenue.")
        st.code(str(e))

# Tab 2: Ask Revenue Chatbot
with tab2:
    st.subheader("Ask Revenue Question")

    question = st.text_input(
        "Masukkan pertanyaan revenue:",
        placeholder="Contoh: poli apa yang paling rendah revenue-nya?"
    )

    if st.button("Tanya"):
        if not question.strip():
            st.warning("Masukkan pertanyaan terlebih dahulu.")
        else:
            try:
                intent = detect_intent(question)
                rank_direction, order_direction, rank_label = get_rank_config(question)

                st.write("Intent terdeteksi:", f"`{intent}`")
                st.write("Arah ranking:", f"`{rank_label}`")

                if intent == "layanan":
                    df = run_agg(
                        "nama_layanan",
                        size=top_n,
                        order_direction=order_direction
                    )

                    if df.empty:
                        st.warning("Data revenue per layanan tidak ditemukan.")
                    else:
                        top = df.iloc[0]
                        st.success(
                            f"Layanan dengan revenue {rank_label} adalah **{top['kategori']}** "
                            f"dengan total revenue **{format_rupiah(top['total_revenue'])}** "
                            f"dari **{int(top['jumlah_transaksi'])} transaksi**."
                        )
                        st.dataframe(df, use_container_width=True)
                        st.bar_chart(df.set_index("kategori")["total_revenue"])

                elif intent == "poli":
                    df = run_agg(
                        "poli",
                        size=top_n,
                        order_direction=order_direction
                    )

                    if df.empty:
                        st.warning("Data revenue per poli tidak ditemukan.")
                    else:
                        top = df.iloc[0]
                        st.success(
                            f"Poli dengan revenue {rank_label} adalah **{top['kategori']}** "
                            f"dengan total revenue **{format_rupiah(top['total_revenue'])}** "
                            f"dari **{int(top['jumlah_transaksi'])} transaksi**."
                        )
                        st.dataframe(df, use_container_width=True)
                        st.bar_chart(df.set_index("kategori")["total_revenue"])

                elif intent == "dokter":
                    df = run_agg(
                        "nama_dokter",
                        size=top_n,
                        order_direction=order_direction
                    )

                    if df.empty:
                        st.warning("Data revenue per dokter tidak ditemukan.")
                    else:
                        top = df.iloc[0]
                        st.success(
                            f"Dokter dengan kontribusi revenue {rank_label} adalah **{top['kategori']}** "
                            f"dengan total revenue **{format_rupiah(top['total_revenue'])}** "
                            f"dari **{int(top['jumlah_transaksi'])} transaksi**."
                        )
                        st.dataframe(df, use_container_width=True)

                elif intent == "payer":
                    df = run_agg(
                        "payer",
                        size=top_n,
                        order_direction=order_direction
                    )

                    if df.empty:
                        st.warning("Data revenue per payer tidak ditemukan.")
                    else:
                        top = df.iloc[0]
                        st.success(
                            f"Payer dengan kontribusi revenue {rank_label} adalah **{top['kategori']}** "
                            f"dengan total revenue **{format_rupiah(top['total_revenue'])}** "
                            f"dari **{int(top['jumlah_transaksi'])} transaksi**."
                        )
                        st.dataframe(df, use_container_width=True)
                        st.bar_chart(df.set_index("kategori")["total_revenue"])

                elif intent == "trend":
                    df = run_revenue_trend()

                    if df.empty:
                        st.warning("Data revenue trend tidak ditemukan.")
                    else:
                        st.success("Berikut revenue trend berdasarkan bulan.")
                        st.dataframe(df, use_container_width=True)
                        st.line_chart(df.set_index("bulan")["total_revenue"])

                elif intent == "total":
                    total = run_total_revenue()

                    st.success(
                        f"Total revenue rumah sakit adalah **{format_rupiah(total['total_revenue'])}** "
                        f"dari **{int(total['jumlah_transaksi'])} transaksi**. "
                        f"Rata-rata revenue per transaksi adalah **{format_rupiah(total['avg_revenue'])}**."
                    )

                else:
                    results = search_revenue_chunks(question, top_k=top_k_semantic)

                    if not results:
                        st.warning("Tidak ada hasil relevan ditemukan.")
                    else:
                        best = results[0]["_source"]

                        st.success(
                            f"Hasil paling relevan adalah transaksi layanan **{best.get('nama_layanan')}** "
                            f"dengan revenue **{format_rupiah(best.get('revenue'))}** "
                            f"di **{best.get('poli')}** oleh dokter **{best.get('nama_dokter')}**."
                        )

                        st.markdown("### Revenue Chunk yang Ditemukan")
                        st.info(best.get("chunk_text"))

                        rows = []

                        for hit in results:
                            s = hit["_source"]
                            rows.append({
                                "score": hit["_score"],
                                "layanan": s.get("nama_layanan"),
                                "poli": s.get("poli"),
                                "dokter": s.get("nama_dokter"),
                                "payer": s.get("payer"),
                                "status_pembayaran": s.get("status_pembayaran"),
                                "revenue": s.get("revenue"),
                                "chunk": s.get("chunk_text")
                            })

                        df_results = pd.DataFrame(rows)
                        st.dataframe(df_results, use_container_width=True)

            except Exception as e:
                st.error("Terjadi error saat memproses pertanyaan.")
                st.code(str(e))

# Tab 3: Semantic Revenue Search
with tab3:
    st.subheader("Semantic Search pada Revenue Chunk")

    st.markdown(
        """
        Tab ini digunakan untuk mencari transaksi revenue berdasarkan pertanyaan bebas.
        Pencarian dilakukan menggunakan vector search pada index `rs_revenue_chunk_index`.
        """
    )

    semantic_question = st.text_input(
        "Masukkan pertanyaan bebas:",
        placeholder="Contoh: layanan tidak dicover dengan revenue tinggi"
    )

    if st.button("Cari Semantic Revenue"):
        if not semantic_question.strip():
            st.warning("Masukkan pertanyaan terlebih dahulu.")
        else:
            try:
                results = search_revenue_chunks(
                    semantic_question,
                    top_k=top_k_semantic
                )

                if not results:
                    st.warning("Tidak ada hasil relevan ditemukan.")
                else:
                    st.success(f"Ditemukan {len(results)} hasil relevan.")

                    for i, hit in enumerate(results, start=1):
                        s = hit["_source"]

                        with st.expander(
                            f"Hasil {i} | {s.get('nama_layanan')} | {format_rupiah(s.get('revenue'))} | Score {round(hit['_score'], 4)}"
                        ):
                            col1, col2, col3 = st.columns(3)

                            with col1:
                                st.write("**ID Transaksi:**", s.get("id_transaksi"))
                                st.write("**ID Kunjungan:**", s.get("id_kunjungan"))
                                st.write("**Pasien:**", s.get("nama_pasien"))

                            with col2:
                                st.write("**Layanan:**", s.get("nama_layanan"))
                                st.write("**Poli:**", s.get("poli"))
                                st.write("**Dokter:**", s.get("nama_dokter"))

                            with col3:
                                st.write("**Payer:**", s.get("payer"))
                                st.write("**Status:**", s.get("status_pembayaran"))
                                st.write("**Revenue:**", format_rupiah(s.get("revenue")))

                            st.markdown("**Chunk Text:**")
                            st.info(s.get("chunk_text"))

            except Exception as e:
                st.error("Terjadi error saat melakukan semantic search.")
                st.code(str(e))