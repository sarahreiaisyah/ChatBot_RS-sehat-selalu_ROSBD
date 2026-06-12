from opensearchpy import OpenSearch

INDEX_NAME = "rs_revenue_index"

client = OpenSearch(
    hosts=[{"host": "localhost", "port": 9200}],
    http_compress=True,
    use_ssl=False,
    verify_certs=False
)

def print_buckets(title, buckets):
    print("\n" + title)
    print("=" * 80)
    for b in buckets:
        print(b["key"], "=>", b["total_revenue"]["value"])

# 1. Revenue per layanan
query_layanan = {
    "size": 0,
    "aggs": {
        "revenue_per_layanan": {
            "terms": {
                "field": "nama_layanan",
                "size": 10,
                "order": {"total_revenue": "desc"}
            },
            "aggs": {
                "total_revenue": {"sum": {"field": "revenue"}}
            }
        }
    }
}

# 2. Revenue per poli
query_poli = {
    "size": 0,
    "aggs": {
        "revenue_per_poli": {
            "terms": {
                "field": "poli",
                "size": 10,
                "order": {"total_revenue": "desc"}
            },
            "aggs": {
                "total_revenue": {"sum": {"field": "revenue"}}
            }
        }
    }
}

# 3. Revenue per dokter
query_dokter = {
    "size": 0,
    "aggs": {
        "revenue_per_dokter": {
            "terms": {
                "field": "nama_dokter",
                "size": 10,
                "order": {"total_revenue": "desc"}
            },
            "aggs": {
                "total_revenue": {"sum": {"field": "revenue"}}
            }
        }
    }
}

# 4. Revenue per payer
query_payer = {
    "size": 0,
    "aggs": {
        "revenue_per_payer": {
            "terms": {
                "field": "payer",
                "size": 10,
                "order": {"total_revenue": "desc"}
            },
            "aggs": {
                "total_revenue": {"sum": {"field": "revenue"}}
            }
        }
    }
}

# 5. Revenue trend per bulan
query_trend = {
    "size": 0,
    "aggs": {
        "revenue_trend": {
            "terms": {
                "field": "bulan",
                "size": 12,
                "order": {"_key": "asc"}
            },
            "aggs": {
                "total_revenue": {"sum": {"field": "revenue"}}
            }
        }
    }
}

queries = [
    ("Revenue per layanan", query_layanan, "revenue_per_layanan"),
    ("Revenue per poli", query_poli, "revenue_per_poli"),
    ("Revenue per dokter", query_dokter, "revenue_per_dokter"),
    ("Revenue per payer", query_payer, "revenue_per_payer"),
    ("Revenue trend", query_trend, "revenue_trend"),
]

for title, query, agg_name in queries:
    response = client.search(index=INDEX_NAME, body=query)
    buckets = response["aggregations"][agg_name]["buckets"]
    print_buckets(title, buckets)