#!/usr/bin/env bash
# Run the P1 (8-head correctness/equivalence) + P3 (graph capture/replay)
# verification suite inside shh_tilelang_adapt. Captures logs under
# TP_adapt_outdir/logs/. Run on the HOST after deploy_ds41.sh.
set -uo pipefail
OUT=/home/s00910136/tilelang_adapt/TP_adapt_outdir
LOGS=$OUT/logs
mkdir -p "$LOGS"
export PYTHONPATH=$OUT/tests
DEVICE=${DEVICE:-npu:0}

echo "===== P1: 64-head regression (sanity) ====="
docker exec shh_tilelang_adapt bash -lc "
export PYTHONPATH=$OUT/tests ASCEND_RT_VISIBLE_DEVICES=${DEVICE#npu:}
cd $OUT/tests
python3 tp8_harness.py --n1 64 --mode ORI_CMP_SPARSE --device $DEVICE 2>&1
" 2>&1 | grep -vE "FutureWarning|@_deprecated|Warning|warn" | tee "$LOGS/p1_64head_regression.log"
R64=${PIPESTATUS[0]}

echo "===== P1: 8-head global-shard equivalence (3 modes + FD shape) ====="
docker exec shh_tilelang_adapt bash -lc "
export PYTHONPATH=$OUT/tests ASCEND_RT_VISIBLE_DEVICES=${DEVICE#npu:}
cd $OUT/tests
python3 tp8_equivalence.py --device $DEVICE 2>&1
" 2>&1 | grep -vE "FutureWarning|@_deprecated|Warning|warn" | tee "$LOGS/p1_8head_equivalence.log"
REQ=${PIPESTATUS[0]}

echo "===== P3: ACL graph capture/replay (8-head) ====="
docker exec shh_tilelang_adapt bash -lc "
export PYTHONPATH=$OUT/tests ASCEND_RT_VISIBLE_DEVICES=${DEVICE#npu:}
cd $OUT/tests
python3 tp8_graph.py --device $DEVICE 2>&1
" 2>&1 | grep -vE "FutureWarning|@_deprecated|Warning|warn" | tee "$LOGS/p3_graph_8head.log"
RGR=${PIPESTATUS[0]}

echo
echo "===== VERIFY SUMMARY ====="
echo "64-head regression : $( [ $R64 -eq 0 ] && echo PASS || echo FAIL )  (log: $LOGS/p1_64head_regression.log)"
echo "8-head equivalence : $( [ $REQ -eq 0 ] && echo PASS || echo FAIL )  (log: $LOGS/p1_8head_equivalence.log)"
echo "8-head graph       : $( [ $RGR -eq 0 ] && echo PASS || echo FAIL )  (log: $LOGS/p3_graph_8head.log)"
