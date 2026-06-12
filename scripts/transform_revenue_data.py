import pandas as pd
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_FILE = os.path.join(DATA_DIR, "revenue_documents.json")

pasien = pd.read_csv(os.path.join(DATA_DIR, "pasien.csv"))
asuransi = pd.read_csv(os.path.join(DATA_DIR, "asuransi.csv"))
kunjungan = pd.read_csv(os.path.join(DATA_DIR, "kunjungan.csv"))
dokter = pd.read_csv(os.path.join(DATA_DIR, "dokter.csv"))
layanan = pd.read_csv(os.path.join(DATA_DIR, "layanan.csv"))

def map_poli(nama_tim):
    mapping = {
        "Tim Penyakit Dalam": "Poli Penyakit Dalam",
        "Tim Anak": "Poli Anak",
        "Tim Bedah": "Poli Bedah",
        "Tim Umum": "Poli Umum",
        "Tim Siaga": "IGD"
    }
    return mapping.get(str(nama_tim), "Poli Lainnya")

def normalize_payer(nama_provider):
    if str(nama_provider).lower() == "tidak ada":
        return "Self-pay"
    return str(nama_provider)

# Gabungkan kunjungan + pasien + asuransi
df = kunjungan.merge(pasien, on="id_pasien", how="left")
df = df.merge(asuransi, on="id_asuransi", how="left")

# Siapkan master dokter
dokter_master = dokter.drop_duplicates(subset=["id_dokter"]).reset_index(drop=True)

documents = []

for _, row in df.iterrows():
    id_kunjungan = int(row["id_kunjungan"])

    # Ambil layanan untuk kunjungan
    layanan_kunjungan = layanan[layanan["id_kunjungan"] == id_kunjungan]

    # Ambil dokter berdasarkan id_kunjungan
    dokter_kunjungan = dokter[dokter["id_kunjungan"] == id_kunjungan]

    # Kalau kosong, assign dokter cyclic
    if dokter_kunjungan.empty:
        posisi_dokter = (id_kunjungan - 1) % len(dokter_master)
        dokter_kunjungan = dokter_master.iloc[[posisi_dokter]]

    dokter_row = dokter_kunjungan.iloc[0]

    nama_dokter = str(dokter_row["nama_dokter"])
    spesialisasi = str(dokter_row["spesialisasi"])

    tanggal = pd.to_datetime(row["tanggal_kunjungan"], errors="coerce")
    tanggal_str = tanggal.strftime("%Y-%m-%d") if not pd.isna(tanggal) else str(row["tanggal_kunjungan"])
    bulan_str = tanggal.strftime("%Y-%m") if not pd.isna(tanggal) else "unknown"

    poli = map_poli(row["nama_tim"])
    payer = normalize_payer(row["nama_provider"])

    for idx, l in layanan_kunjungan.iterrows():
        id_layanan = int(l["id_layanan"])
        nama_layanan = str(l["nama_layanan"])
        revenue = float(l["biaya"])
        cover = bool(l["cover"])

        id_transaksi = f"{id_kunjungan}_{id_layanan}"

        text = (
            f"Pada tanggal {tanggal_str}, pasien {row['nama_pasien']} menerima layanan "
            f"{nama_layanan} di {poli}. Dokter yang menangani adalah {nama_dokter} "
            f"dengan spesialisasi {spesialisasi}. Payer atau penanggung pembayaran adalah {payer}. "
            f"Status pembayaran adalah {row['status_pembayaran']} dengan metode {row['metode_pembayaran']}. "
            f"Revenue dari layanan ini adalah Rp{int(revenue):,}. "
            f"Layanan ini {'dicover' if cover else 'tidak dicover'} oleh payer."
        )

        doc = {
            "id_transaksi": id_transaksi,
            "id_kunjungan": id_kunjungan,
            "id_layanan": id_layanan,
            "tanggal_kunjungan": tanggal_str,
            "bulan": bulan_str,
            "id_pasien": int(row["id_pasien"]),
            "nama_pasien": str(row["nama_pasien"]),
            "is_vip": bool(row["is_vip"]),
            "nama_layanan": nama_layanan,
            "poli": poli,
            "nama_tim": str(row["nama_tim"]),
            "id_dokter": int(dokter_row["id_dokter"]),
            "nama_dokter": nama_dokter,
            "spesialisasi": spesialisasi,
            "payer": payer,
            "nama_provider": str(row["nama_provider"]),
            "status_pembayaran": str(row["status_pembayaran"]),
            "metode_pembayaran": str(row["metode_pembayaran"]),
            "cover": cover,
            "revenue": revenue,
            "text": text
        }

        documents.append(doc)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(documents, f, ensure_ascii=False, indent=2)

print(f"Berhasil membuat {len(documents)} dokumen revenue.")
print(f"File output: {OUTPUT_FILE}")