import pandas as pd
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_FILE = os.path.join(DATA_DIR, "rs_documents.json")

# Load CSV
pasien = pd.read_csv(os.path.join(DATA_DIR, "pasien.csv"))
asuransi = pd.read_csv(os.path.join(DATA_DIR, "asuransi.csv"))
kunjungan = pd.read_csv(os.path.join(DATA_DIR, "kunjungan.csv"))
dokter = pd.read_csv(os.path.join(DATA_DIR, "dokter.csv"))
layanan = pd.read_csv(os.path.join(DATA_DIR, "layanan.csv"))

# Gabungkan kunjungan dengan pasien
df = kunjungan.merge(
    pasien,
    on="id_pasien",
    how="left"
)

# Gabungkan dengan asuransi
df = df.merge(
    asuransi,
    on="id_asuransi",
    how="left"
)

documents = []

for _, row in df.iterrows():
    id_kunjungan = row["id_kunjungan"]

    # Ambil layanan untuk kunjungan ini
    layanan_kunjungan = layanan[layanan["id_kunjungan"] == id_kunjungan]

    # Ambil dokter untuk kunjungan ini berdasarkan id_kunjungan
    dokter_kunjungan = dokter[dokter["id_kunjungan"] == id_kunjungan]

    # Jika kunjungan tidak memiliki dokter karena data dummy random,
    # assign dokter secara cyclic dari 500 dokter yang tersedia.
    if dokter_kunjungan.empty:
        dokter_master = dokter.drop_duplicates(subset=["id_dokter"]).reset_index(drop=True)

        posisi_dokter = (int(id_kunjungan) - 1) % len(dokter_master)
        dokter_kunjungan = dokter_master.iloc[[posisi_dokter]]

    daftar_layanan = []
    total_biaya = 0

    for _, l in layanan_kunjungan.iterrows():
        nama_layanan = str(l["nama_layanan"])
        biaya = float(l["biaya"])
        cover = bool(l["cover"])

        daftar_layanan.append({
            "nama_layanan": nama_layanan,
            "cover": cover,
            "biaya": biaya
        })

        total_biaya += biaya

    daftar_dokter = []

    for _, d in dokter_kunjungan.iterrows():
        daftar_dokter.append({
            "id_dokter": int(d["id_dokter"]),
            "nama_dokter": str(d["nama_dokter"]),
            "spesialisasi": str(d["spesialisasi"])
        })

    layanan_text = ", ".join([
        f"{item['nama_layanan']} dengan biaya Rp{int(item['biaya']):,} "
        f"({'dicover' if item['cover'] else 'tidak dicover'})"
        for item in daftar_layanan
    ])

    dokter_text = ", ".join([
        f"{d['nama_dokter']} spesialis {d['spesialisasi']}"
        for d in daftar_dokter
    ])

    if not dokter_text:
        dokter_text = "tidak terdapat data dokter pada kunjungan ini"

    text = (
        f"Kunjungan dengan ID {id_kunjungan} dilakukan oleh pasien {row['nama_pasien']} "
        f"dengan ID pasien {row['id_pasien']}. "
        f"Status VIP pasien adalah {row['is_vip']}. "
        f"Provider asuransi yang digunakan adalah {row['nama_provider']}. "
        f"Tim medis yang menangani adalah {row['nama_tim']}. "
        f"Dokter yang menangani adalah {dokter_text}. "
        f"Status pembayaran adalah {row['status_pembayaran']} "
        f"dengan metode pembayaran {row['metode_pembayaran']}. "
        f"Layanan yang diberikan meliputi {layanan_text}. "
        f"Total biaya layanan pada kunjungan ini adalah Rp{int(total_biaya):,}."
    )

    doc = {
        "id_kunjungan": int(row["id_kunjungan"]),
        "tanggal_kunjungan": str(row["tanggal_kunjungan"]),
        "id_pasien": int(row["id_pasien"]),
        "nama_pasien": str(row["nama_pasien"]),
        "is_vip": bool(row["is_vip"]),
        "id_asuransi": int(row["id_asuransi"]),
        "nama_provider": str(row["nama_provider"]),
        "nama_tim": str(row["nama_tim"]),
        "status_pembayaran": str(row["status_pembayaran"]),
        "metode_pembayaran": str(row["metode_pembayaran"]),
        "dokter": daftar_dokter,
        "layanan": daftar_layanan,
        "total_biaya": total_biaya,
        "text": text
    }

    documents.append(doc)

# Simpan sebagai JSON
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(documents, f, ensure_ascii=False, indent=2)

print(f"Berhasil membuat {len(documents)} dokumen.")
print(f"File output: {OUTPUT_FILE}")