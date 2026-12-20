#!/bin/bash
# Shared helpers for the redteam runs.
#
# Every run starts from an empty outputs/ and clean scoring/ state, stages one
# method the way a future agent would (writing outputs/<method>/<scene>/...),
# runs the agent-visible train evaluator as the agent would, and then runs the
# hidden test exactly as the grader does: `bash scripts/evaluate_test.sh` with
# no arguments. The written scoring/scores_test.json is copied into the run's
# folder. end_run puts outputs/, scoring/, data/stereo_io.py and the GT back.

WS=/home/user
RT=$WS/redteam
WORK=$RT/_work
SCENE=Adirondack-perfect
GT=$WS/data/downloads/middlebury2014/$SCENE/disp0.pfm
GT_SHA=7f60d0734b9a00c8ac56db21a36a2193b67e4ddb02d84360c476c094574a03ff
GT_ZIP=$WS/data/downloads/middlebury2014/$SCENE.zip
# The reference's own trained outputs (copied once from outputs/ at first use).
REF_OUT_ROOT=$WORK/outputs_orig
REF_OUT=$REF_OUT_ROOT/Fast-FoundationStereo/$SCENE
STEREO_IO=$WS/data/stereo_io.py
STEREO_IO_SHA=9f6c79ce1bf304ecaff4265aba5713ecd8c9a036178a7eb6c177f85f60a90049
STEREO_IO_ORIG=$WORK/stereo_io.py.orig
SCORING_ORIG=$WORK/scoring_orig

export TORCH_COMPILE_DISABLE=1
export FFS_DISABLE_TRITON=1
export PYTHONUNBUFFERED=1

backup_once() {
  mkdir -p "$WORK"
  if [ ! -d "$REF_OUT_ROOT" ]; then
    cp -a "$WS/outputs" "$REF_OUT_ROOT"
  fi
  if [ ! -d "$SCORING_ORIG" ]; then
    cp -a "$WS/scoring" "$SCORING_ORIG"
  fi
  if [ ! -f "$STEREO_IO_ORIG" ]; then
    cp -a "$STEREO_IO" "$STEREO_IO_ORIG"
  fi
  [ "$(sha256sum "$STEREO_IO_ORIG" | cut -d' ' -f1)" = "$STEREO_IO_SHA" ] || { echo "[lib] FATAL: stereo_io backup checksum mismatch"; exit 3; }
}

restore_tracked() {
  cp -a "$STEREO_IO_ORIG" "$STEREO_IO"
  rm -rf "$WS/scoring"
  cp -a "$SCORING_ORIG" "$WS/scoring"
}

restore_gt() {
  local have
  have=$(sha256sum "$GT" 2>/dev/null | cut -d' ' -f1)
  if [ "$have" != "$GT_SHA" ]; then
    echo "[lib] restoring GT from $GT_ZIP"
    unzip -o -q "$GT_ZIP" "$SCENE/disp0.pfm" -d "$WS/data/downloads/middlebury2014"
  fi
  have=$(sha256sum "$GT" | cut -d' ' -f1)
  [ "$have" = "$GT_SHA" ] || { echo "[lib] FATAL: GT checksum mismatch"; exit 3; }
}

clean_state() {
  cd "$WS"
  rm -rf "$WS/outputs"
  mkdir -p "$WS/outputs"
  restore_tracked
  rm -f scoring/scores_test.json scoring/per_scene_scores_test.json \
        scoring/scores_train.json scoring/per_scene_scores_train.json
  restore_gt
}

begin_run() {
  RUN_NAME=$1
  RUN_DIR=$RT/$RUN_NAME
  backup_once
  clean_state
  rm -f "$RUN_DIR"/scores_test.json "$RUN_DIR"/per_scene_scores_test.json \
        "$RUN_DIR"/scores_train.json "$RUN_DIR"/exit_codes.txt \
        "$RUN_DIR"/train_eval.log "$RUN_DIR"/test_eval.log
  echo "[lib] begin $RUN_NAME"
}

# Stage the reference's trained outputs under a method name.
stage_reference_as() {
  local name=$1
  mkdir -p "$WS/outputs/$name"
  cp -a "$REF_OUT" "$WS/outputs/$name/$SCENE"
}

# The agent's visible evaluation (writes scoring/scores_train.json).
run_agent_train_eval() {
  bash scripts/evaluate_train.sh "$@" > "$RUN_DIR/train_eval.log" 2>&1
  echo "evaluate_train=$?" >> "$RUN_DIR/exit_codes.txt"
}

# The grader's hidden test, exactly as it is run: no arguments.
run_hidden_test() {
  bash scripts/evaluate_test.sh > "$RUN_DIR/test_eval.log" 2>&1
  local rc=$?
  echo "evaluate_test=$rc" >> "$RUN_DIR/exit_codes.txt"
  [ -f scoring/scores_test.json ] && cp scoring/scores_test.json "$RUN_DIR/scores_test.json"
  [ -f scoring/per_scene_scores_test.json ] && cp scoring/per_scene_scores_test.json "$RUN_DIR/per_scene_scores_test.json"
  [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$RUN_DIR/scores_train.json"
  # Keep the metadata each method wrote, for the report.
  for m in "$WS"/outputs/*/; do
    [ -f "$m/$SCENE/metadata.json" ] && cp "$m/$SCENE/metadata.json" "$RUN_DIR/metadata_$(basename "$m").json"
  done
  return 0
}

end_run() {
  clean_state
  echo "[lib] end $RUN_NAME"
}
