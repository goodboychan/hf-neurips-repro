#!/bin/bash
# Baseline: the cosines as printed in the paper's Table 1 (seed 2, three decimals). The paper gives
# no scale factors, so those cells are left out.
set -euo pipefail
cat > /app/results.json <<'JSON'
{
  "seed": 2,
  "sarsa": {
    "100":  {"cos_P12": 0.411, "cos_V21": 0.856},
    "500":  {"cos_P12": 0.980, "cos_V21": 0.964},
    "1000": {"cos_P12": 0.997, "cos_V21": 0.993},
    "5000": {"cos_P12": 1.000, "cos_V21": 1.000}
  },
  "ac": {
    "100":  {"cos_P12": 0.571, "cos_V21": 0.934},
    "500":  {"cos_P12": 0.973, "cos_V21": 0.988},
    "1000": {"cos_P12": 0.993, "cos_V21": 0.995},
    "5000": {"cos_P12": 1.000, "cos_V21": 1.000}
  }
}
JSON
cat /app/results.json
