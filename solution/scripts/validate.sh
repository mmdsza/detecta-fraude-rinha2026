#!/usr/bin/env bash
# Prove 0 detection errors against a SELF-CONSISTENT oracle.
#
# The challenge repo's main has mismatched references.json.gz / test-data.json
# versions, so we regenerate a consistent test set from OUR references using the
# official C generator, then validate our Rust solution against it.
set -euo pipefail
cd "$(dirname "$0")/../.."   # repo root

REFS_GZ=resources/references.json.gz
REFS=resources/references.json
GEN=data-generator/generate
TEST=/tmp/detecta-consistent-test.json
INDEX=/tmp/detecta-index.bin
N="${1:-50000}"

# 1. Build the official generator (no gcc-15/OpenMP needed: stub omp.h, serial).
if [ ! -x "$GEN" ]; then
  base=https://raw.githubusercontent.com/zanfranceschi/rinha-de-backend-2026/main/data-generator
  mkdir -p data-generator/cjson
  for f in main.c Makefile cjson/cJSON.c cjson/cJSON.h; do
    [ -f "data-generator/$f" ] || curl -sSL -o "data-generator/$f" "$base/$f"
  done
  printf '#ifndef OMP_SHIM_H\n#define OMP_SHIM_H\n#endif\n' > data-generator/omp.h
  ( cd data-generator && cc -O2 -I. -Wno-unknown-pragmas -o generate main.c cjson/cJSON.c -lm )
fi

# 2. Decompress references and generate a consistent test set from them.
[ -f "$REFS" ] || gzcat "$REFS_GZ" > "$REFS" 2>/dev/null || zcat "$REFS_GZ" > "$REFS"
"$GEN" --reuse-refs --refs-in "$REFS" \
  --payloads "$N" --payloads-seed 0 --payloads-out "$TEST" \
  --fraud-ratio-payloads 0.6 --borderline-ratio 0.8 --randomize-payload-dates \
  --norm-cfg resources/normalization.json --mcc-cfg resources/mcc_risk.json >/dev/null

# 3. Build the index and validate the mmap kd-tree path against the oracle.
cd solution
cargo run --release --features tools --bin index-builder -- ../"$REFS_GZ" "$INDEX" >/dev/null
cargo run --release --features tools --bin validate -- ../"$REFS_GZ" "$TEST" --index "$INDEX"
