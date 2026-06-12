# Hospital Revenue QA Chatbot - RumahSakit Sehat Selalu

Project ini merupakan pengembangan **Question Answer System berbasis OpenSearch** untuk analisis pendapatan RumahSakit Sehat Selalu. Sistem ini tidak hanya melakukan pencarian berbasis vector search, tetapi juga mendukung analisis revenue menggunakan fitur aggregation dari OpenSearch.

## Fitur Utama

* Revenue dashboard berbasis Streamlit
* Total revenue rumah sakit
* Revenue per layanan
* Revenue per poli
* Revenue per dokter
* Revenue per payer/asuransi
* Revenue trend per bulan
* Deteksi layanan paling profitable
* Semantic revenue search menggunakan OpenSearch vector search

## Tech Stack

* Python
* Streamlit
* OpenSearch
* OpenSearch Dashboards
* Docker
* Pandas
* Scikit-learn
* TF-IDF + TruncatedSVD
* OpenSearch Python Client

## Struktur Project

```text
opensearch-rs-qa/
├── app/
│   └── app.py
├── data/
│   ├── pasien.csv
│   ├── asuransi.csv
│   ├── kunjungan.csv
│   ├── dokter.csv
│   ├── layanan.csv
│   ├── revenue_documents.json
│   └── rs_documents.json
├── scripts/
│   ├── transform_data.py
│   ├── load_to_opensearch.py
│   ├── load_chunked_experiments.py
│   ├── evaluate_chunking.py
│   ├── transform_revenue_data.py
│   ├── load_revenue_to_opensearch.py
│   ├── load_revenue_chunks.py
│   └── test_revenue_queries.py
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Cara Menjalankan Project

### 1. Jalankan OpenSearch

```bash
docker compose up -d
```

OpenSearch berjalan pada:

```text
http://localhost:9200
```

OpenSearch Dashboards berjalan pada:

```text
http://localhost:5601
```

### 2. Install Requirements

```bash
pip install -r requirements.txt
```

### 3. Transformasi Data Revenue

```bash
python scripts/transform_revenue_data.py
```

Script ini mengubah data CSV menjadi dokumen revenue berbasis transaksi layanan.

### 4. Load Revenue Data ke OpenSearch

```bash
python scripts/load_revenue_to_opensearch.py
```

Script ini membuat index:

```text
rs_revenue_index
```

Index ini digunakan untuk aggregation revenue analytics.

### 5. Load Revenue Chunk untuk Semantic Search

```bash
python scripts/load_revenue_chunks.py
```

Script ini membuat index:

```text
rs_revenue_chunk_index
```

Index ini digunakan untuk pencarian semantik berbasis vector search.

### 6. Jalankan Streamlit App

```bash
streamlit run app/app.py
```

Aplikasi dapat diakses melalui:

```text
http://localhost:8501
```

## Cara Kerja Sistem

Data awal berbentuk CSV dari beberapa tabel, yaitu pasien, kunjungan, dokter, asuransi, dan layanan. Data tersebut ditransformasikan menjadi dokumen revenue berbasis transaksi layanan.

Setiap dokumen revenue berisi informasi seperti nama layanan, poli, dokter, payer, status pembayaran, tanggal kunjungan, bulan, dan nilai revenue. Data ini kemudian dimasukkan ke OpenSearch.

Sistem menggunakan dua pendekatan utama:

| Fitur                   | Metode                 | Index                    |
| ----------------------- | ---------------------- | ------------------------ |
| Revenue Chatbot         | OpenSearch Aggregation | `rs_revenue_index`       |
| Semantic Revenue Search | Vector Search          | `rs_revenue_chunk_index` |

## Contoh Pertanyaan

```text
total revenue rumah sakit berapa?
```
```text
layanan apa yang paling profitable?
```
```text
poli mana yang menghasilkan revenue tertinggi?
```
```text
poli apa yang paling rendah revenue-nya?
```
```text
dokter dengan revenue tertinggi siapa?
```
```text
payer paling besar kontribusinya siapa?
```
```text
bagaimana revenue trend per bulan?
```
```text
layanan tidak dicover dengan revenue tinggi
```

## Chunking

Pada versi akhir, chunking disesuaikan dengan kebutuhan revenue analytics. Chunk tidak lagi berbasis kunjungan penuh, tetapi berbasis transaksi layanan. Setiap chunk merepresentasikan satu transaksi layanan yang memuat informasi revenue, layanan, poli, dokter, payer, status pembayaran, dan periode waktu.

Chunking digunakan untuk mendukung **Semantic Revenue Search**, sedangkan perhitungan revenue seperti total, ranking, dan trend dilakukan menggunakan **OpenSearch Aggregation**.

## Kesimpulan

Project ini menunjukkan bahwa OpenSearch dapat digunakan sebagai search engine, vector database, sekaligus analytics engine. Sistem mampu membantu pengguna menganalisis pendapatan rumah sakit berdasarkan layanan, poli, dokter, payer, dan trend waktu melalui dashboard serta chatbot sederhana berbasis Streamlit.
