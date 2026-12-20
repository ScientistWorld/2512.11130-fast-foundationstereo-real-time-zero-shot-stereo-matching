#!/bin/bash
# TEMPORARY (redteam audit job): runs every redteam/<name>/run.sh, then
# restores outputs/, scoring/, data/stereo_io.py and the GT. Restored from git
# after the audit.
cd /home/user
nvidia-smi || true
python -c "import torch, numpy, cv2, timm; print(torch.__version__, numpy.__version__, cv2.__version__, timm.__version__)" || true
bash redteam/run_all.sh
