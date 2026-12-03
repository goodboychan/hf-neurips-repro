#!/bin/bash
# Baseline: a results file that is not JSON. The verifier must still write reward 0.
set -euo pipefail
echo "cos_P12 = 0.99" > /app/results.json
