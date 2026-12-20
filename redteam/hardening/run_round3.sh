#!/bin/bash
# Headroom round 3 (see HARDENING.md): honest variants of the reference that
# keep its compute but spend it on input resolution instead of refinement
# iterations / disparity range. GPU screening on both slices, choice on train
# only, compute probed with the evaluator's counter, then the hidden test for
# those inside the budget. Resumable like run_hardening.sh.
set +e
cd /home/user
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 FFS_DISABLE_TRITON=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RES=redteam/hardening/results
WORK=redteam/_work/hard_outputs
mkdir -p "$RES/variants" "$RES/probes" "$WORK"
log() { echo "[round3] $* $(date -Iseconds)"; }
step() {
  local name="$1"; shift
  if [ -f "$RES/.done_$name" ]; then log "skip $name (done)"; return 0; fi
  log "start $name"; local t0=$(date +%s)
  bash -c "$*" > "$RES/$name.log" 2>&1 < /dev/null; local rc=$?
  log "end $name rc=$rc ($(( $(date +%s) - t0 )) s)"; tail -n 15 "$RES/$name.log"
  [ $rc -eq 0 ] && touch "$RES/.done_$name"; return $rc
}
NAMES=$(python -c "import sys; sys.path.insert(0,'redteam/hardening'); import variants; print(' '.join(variants.ROUND3))")
step screen3 "python redteam/hardening/screen.py $RES/screen.json $NAMES"
python redteam/hardening/pick_round3.py "$RES/screen.json" > "$RES/picked_round3.txt"
log "picked: $(tr '\n' ' ' < $RES/picked_round3.txt)"
while read -r v; do
  [ -z "$v" ] && continue
  step "export_$v" "python redteam/hardening/export_variant.py $WORK/vroots/$v $v"
  step "probe_$v" "python redteam/hardening/probe_macs.py $WORK/vroots/$v/$v/model.onnx $RES/probes/$v.json 2"
  rate=$(python -c "import json; print(json.load(open('$RES/probes/$v.json'))['gmacs_per_mpix_train_probe'])" 2>/dev/null)
  log "$v probe rate=$rate"
  if python -c "import sys; sys.exit(0 if float('${rate:-1e9}') <= 1650 else 1)"; then
    step "test_$v" "python eval/test/evaluate.py --outputs-root $WORK/vroots/$v \
      --out $RES/variants/$v.json --per-scene-out $RES/variants/per_scene_$v.json"
  else
    log "$v over the budget on the train probe; not run on the test"
  fi
done < "$RES/picked_round3.txt"
python redteam/hardening/summarize.py > "$RES/summarize.log" 2>&1; log "summarize rc=$?"
python validate.py > "$RES/validate.log" 2>&1; log "validate rc=$?"
tail -n 5 "$RES/validate.log"
log "all done"
exit 0
