# Frozen FAISS inventory

The manuscript reports 19,002 index positions, mapped to SQLite IDs 1–19,002 via idx+1. Audit the supplied metadata without modifying the database:

```bash
python audit_frozen_index.py
# Optional direct verification with the actual saved index on the server:
python audit_frozen_index.py --faiss /path/to/faiss_index.bin
```

The provided JSON was derived from the supplied SQLite metadata and the reported index size. The FAISS binary is not included in this package. The two duplicate startup mappings count as index positions (19,000 distinct linked paths). Counts and shares in Table S2 refer to index positions. Original source-pool model-year ranges and SST/T300 climatologies remain separately labeled because the physical fields needed to recompute them are not supplied. The database and all original model/training/inference code are unchanged.
