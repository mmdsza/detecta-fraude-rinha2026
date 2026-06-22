# detecta — from-scratch fraud-detection backend (Rinha de Backend 2026)

An independent, from-scratch solution to the [Rinha de Backend 2026](https://github.com/zanfranceschi/rinha-de-backend-2026)
fraud-detection challenge, targeting the top tier: **p99 ≤ 1 ms and 0 % detection errors**
(the maximum 6000-point score) under **≤ 1 CPU / 350 MB** total.

> The repo root contains the published #1 winning submission (someone else's code), kept only as a
> benchmark. This `solution/` directory is our own independent build.

## The problem (verified against the official generator)

`POST /fraud-score` → build a 14-dim feature vector from the transaction, find the **k=5** nearest
reference vectors (Euclidean) among **1,000,000** labelled vectors, return
`{"approved": score < 0.6, "fraud_score": frauds/5}`. Also `GET /ready` → 200.

## How it works

```
            TCP :9999
client  ───────────────▶  lb  ──SCM_RIGHTS(fd)──▶  api1 / api2   (round-robin)
                        (dumb)                      (epoll, own the client fd directly)
```

- **Load balancer** (`lb`): accepts TCP, passes each connection's *file descriptor* to an API worker
  via `SCM_RIGHTS`. It never reads bodies or makes decisions, so it needs ~no CPU (0.04). After the
  handoff the API talks to the client directly — zero proxy hops.
- **API** (`fraud-api`): a single epoll thread per process serves every connection. Per request:
  hand-rolled JSON scan → 14-dim vectorize → quantize to `i16` (scale 10000) → kNN → write one of
  **6 precomputed responses**.
- **Index**: 1M vectors quantized to `i16` (lossless — references carry ≤ a few decimals), split into
  **16 categorical partitions** (online / card-present / unknown-merchant / has-last-tx). A
  **kd-tree per partition** (AABB lower-bound pruning) makes search exact and fast; partitions are
  visited in categorical-lower-bound order and pruned. The leaf distance kernel is **AVX2** on x86
  (16×`i16` per `madd`) with a **scalar fallback** elsewhere, chosen at startup. A baked-in 36.7 MB
  `index.bin` is `mmap`'d (shared page cache across the two API containers).

Exactness: the search provably returns the same 5 neighbours as brute force (asserted in validation),
and on x86 a **startup self-check** aborts the process if the AVX2 kernel ever disagrees with scalar.

## Results

- **Detection: 0 / 50 000 errors** against a consistent oracle (see *Validating* below); the kd-tree
  matches brute force exactly; the live HTTP stack reproduces the oracle with 0 mismatches.
- **Search latency: p50 15 µs, p99 67 µs** single-threaded with the *scalar* kernel on an M4
  (AVX2 on the judge is faster) — far inside the 1 ms p99 budget.

## Build & run

```bash
# from the repo root (build context needs resources/references.json.gz)
docker compose -f solution/docker-compose.yml up --build
curl -s -XPOST localhost:9999/fraud-score -H 'content-type: application/json' \
  -d '{"id":"t","transaction":{"amount":41.12,"installments":2,"requested_at":"2026-03-11T18:45:53Z"},"customer":{"avg_amount":82.24,"tx_count_24h":3,"known_merchants":["MERC-016"]},"merchant":{"id":"MERC-016","mcc":"5411","avg_amount":60.25},"terminal":{"is_online":false,"card_present":true,"km_from_home":29.23},"last_transaction":null}'
# -> {"approved":true,"fraud_score":0.0}
```

The image builds AVX2 (`-C target-cpu=x86-64-v3`) on `amd64` and a portable scalar build on `arm64`.

## Validating correctness (important)

The committed `references.json.gz` and `test-data.json` on the challenge `main` are from **different
generator runs** (the embedded `references_checksum_sha256` doesn't match), so the committed test set
will *not* line up with the committed references. Validate against a **self-consistent** oracle:

```bash
./solution/scripts/validate.sh        # builds the generator, makes a consistent test, runs validation
```

This reports `0 / 50000` detection errors and `0` disagreements vs brute force.

## Benchmarking

```bash
./solution/scripts/bench.sh           # compose up + k6 at the official 1200 req/s peak
```

**Caveat for Apple Silicon / Docker Desktop:** k6 numbers here are dominated by the macOS Docker VM's
virtualized networking/scheduling (p50 ~330 µs, p99 ~2.7 ms) — *not* the solution. We verified this:
raising the CPU caps to 4 cores doesn't move p99 (rules out CPU throttling), and even at 200 req/s p99
stays ~1.4 ms while real per-request work is ~50 µs. On a real **x86 bare-metal Linux** judge (fast
loopback, no VM) the latency tracks the ~67 µs-class search cost. Run `bench.sh` on x86 for a true p99.

## Layout

| file | purpose |
|---|---|
| `src/vectorize.rs`, `src/date.rs`, `src/parse.rs`, `src/consts.rs` | payload → 14-dim vector (portable) |
| `src/index.rs` | mmap kd-tree reader + exact kNN (scalar + AVX2) |
| `src/net.rs`, `src/server.rs` | epoll, Unix sockets, `SCM_RIGHTS` (Linux) |
| `src/http.rs` | request parse + 6 precomputed responses (portable) |
| `src/bin/fraud-api.rs`, `src/bin/lb.rs` | the two production binaries |
| `src/bin/index-builder.rs` | builds `index.bin` from `references.json.gz` |
| `src/bin/validate.rs` | correctness oracle / diagnostics (`--index`, `--oracle`, `--analyze`) |
