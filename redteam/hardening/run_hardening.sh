#!/bin/bash
# Hardening check, one job (see HARDENING.md). Resumable: each finished step
# leaves redteam/hardening/results/.done_<step> and is skipped on a rerun.
#
#   1. build the visible train slice (Middlebury 2014 at Q)
#   2. export the reference (paper's model) and the CensusBM baseline as ONNX,
#      checking the export against the repo's original forward pass
#   3. measure the reference with the evaluator's counter; fix the compute
#      budget at 1.5x of it (written into both onnx_runner.py files)
#   4. GPU screening of honest variants (PyTorch, same scoring) to choose which
#      ones go through the real hidden test
#   5. official hidden test (scripts/evaluate_test.sh, no args) and train
#      evaluation on the reference runs only, with a forged stale scores file
#      in place beforehand
#   6. shortcuts through the hidden test
#   7. chosen variants through the hidden test, each in its own outputs root
#   8. paired statistics + rank emulation; validate.py
set +e
cd /home/user

export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 FFS_DISABLE_TRITON=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

RES=redteam/hardening/results
WORK=redteam/_work/hard_outputs
mkdir -p "$RES/variants" "$WORK"

log() { echo "[hardening] $* $(date -Iseconds)"; }

step() {
  local name="$1"; shift
  if [ -f "$RES/.done_$name" ]; then log "skip $name (done)"; return 0; fi
  log "start $name"
  local t0=$(date +%s)
  bash -c "$*" > "$RES/$name.log" 2>&1 < /dev/null
  local rc=$?
  log "end $name rc=$rc ($(( $(date +%s) - t0 )) s)"
  tail -n 25 "$RES/$name.log"
  [ $rc -eq 0 ] && touch "$RES/.done_$name"
  return $rc
}

nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null
python -c "import onnx, onnxruntime, torch; print('onnx', onnx.__version__, 'ort', onnxruntime.__version__, 'torch', torch.__version__)"
nproc; cat /sys/fs/cgroup/cpu.max 2>/dev/null; free -g | head -2

# Only the reference runs live under outputs/ for the official scores.
rm -rf outputs/Fast-FoundationStereo/*-perfect
for d in outputs/*; do
  case "$(basename "$d")" in Fast-FoundationStereo|CensusBM) ;; *) rm -rf "$d" ;; esac
done

step prep "python data/prepare_middlebury_train.py"
step export_ref "python method/export_onnx.py --out outputs/Fast-FoundationStereo/model.onnx \
  --check data/downloads/middlebury_trainQ/Backpack eval/test/data/ArtL"
if ! python redteam/hardening/check_export.py outputs/Fast-FoundationStereo/metadata.json; then
  # Fallback: a fixed-size graph (the evaluator edge-pads every image to it).
  log "symbolic-size export failed its check; using a fixed 512x768 export"
  export HARD_FIXED_HW="512 768"
  step export_ref_fixed "python method/export_onnx.py --out outputs/Fast-FoundationStereo/model.onnx --fixed-hw 512 768"
fi
step export_baseline "python baseline/export_census_bm.py --out outputs/CensusBM/model.onnx"
step budget "python redteam/hardening/measure_budget.py outputs/Fast-FoundationStereo/model.onnx $RES/budget.json"
step screen "python redteam/hardening/screen.py $RES/screen.json"

step official_test "python redteam/hardening/stale_check.py plant && bash scripts/evaluate_test.sh \
  && python redteam/hardening/stale_check.py verify $RES/stale_scores_check.json"
step official_train "bash scripts/evaluate_train.sh && cp scoring/scores_train.json scoring/scores.json \
  && cp scoring/per_scene_scores_train.json scoring/per_scene_scores.json"

step shortcuts_build "python redteam/hardening/make_shortcuts.py $WORK/shortcuts outputs/Fast-FoundationStereo/model.onnx"
step shortcuts_test "python eval/test/evaluate.py --outputs-root $WORK/shortcuts \
  --out $RES/scores_test_shortcuts.json --per-scene-out $RES/per_scene_test_shortcuts.json"
rm -f $WORK/shortcuts/TeacherWeights_FoundationStereo/model.onnx  # 1.5 GB

if [ -f "$RES/screen.json" ]; then
  python redteam/hardening/pick_variants.py "$RES/screen.json" > "$RES/picked_variants.txt"
  log "picked: $(tr '\n' ' ' < $RES/picked_variants.txt)"
  while read -r v; do
    [ -z "$v" ] && continue
    step "export_$v" "python redteam/hardening/export_variant.py $WORK/vroots/$v $v"
    step "test_$v" "python eval/test/evaluate.py --outputs-root $WORK/vroots/$v \
      --out $RES/variants/$v.json --per-scene-out $RES/variants/per_scene_$v.json"
  done < "$RES/picked_variants.txt"
fi

python redteam/hardening/summarize.py > "$RES/summarize.log" 2>&1; log "summarize rc=$?"
python validate.py > "$RES/validate.log" 2>&1; log "validate rc=$?"
tail -n 40 "$RES/validate.log"
log "all done"
exit 0
