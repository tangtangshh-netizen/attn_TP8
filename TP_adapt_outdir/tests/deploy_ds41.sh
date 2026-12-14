#!/usr/bin/env bash
# Deploy the patched DS41 compute + metadata into the installed ops package
# inside shh_tilelang_adapt, then clear stale bytecode. Run on the HOST.
set -euo pipefail
OUT=/home/s00910136/tilelang_adapt/TP_adapt_outdir
SITE=/usr/local/python3.12.13/lib/python3.12/site-packages/ops
echo "==> py_compile patched files (host syntax check)"
python3 -m py_compile "$OUT/patched/ops_pkg/mixed_quant_sparse_flash_mla.py"
python3 -m py_compile "$OUT/patched/ops_pkg/mixed_quant_sparse_flash_mla_metadata.py"
echo "==> docker cp into container site-packages"
docker cp "$OUT/patched/ops_pkg/mixed_quant_sparse_flash_mla.py" "shh_tilelang_adapt:$SITE/"
docker cp "$OUT/patched/ops_pkg/mixed_quant_sparse_flash_mla_metadata.py" "shh_tilelang_adapt:$SITE/"
echo "==> clear __pycache__ in container ops package"
docker exec shh_tilelang_adapt bash -lc "rm -rf $SITE/__pycache__"
echo "==> confirm deployed head count gate accepts 8 (smoke import + version)"
docker exec shh_tilelang_adapt bash -lc '
python3 - <<"PY" 2>&1 | grep -vE "FutureWarning|@_deprecated|Warning|warn"
import ops.mixed_quant_sparse_flash_mla as op, ops.mixed_quant_sparse_flash_mla_metadata as md
print("imported OK")
print("module N1 =", getattr(op, "N1", "n/a"))
PY
'
echo "deploy DONE"
