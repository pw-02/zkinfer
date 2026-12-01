#!/usr/bin/env bash
# Validate an already prepared AMI; dependency installation is intentionally separate.
set -euo pipefail
python_bin="${PYTHON_BIN:-python3}"
command -v aws
"$python_bin" -c 'import ezkl, grpc, omegaconf, boto3; print("Python dependencies available")'
