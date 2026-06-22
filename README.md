# detecta-fraude — from-scratch Rinha de Backend 2026 solution

Rust fraud-detection backend: partitioned kd-tree + AVX2, epoll API, SCM_RIGHTS
fd-passing load balancer. Code and docs are in [`solution/`](solution/).

CI (`.github/workflows/x86-bench.yml`) validates AVX2==scalar with 0 detection
errors against a self-consistent oracle and benchmarks on x86 Linux.
