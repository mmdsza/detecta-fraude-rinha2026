#!/usr/bin/env bash
# Bring up the stack and run k6 at the official 1200 req/s peak.
# Run this on x86 bare-metal Linux for a representative p99 (on macOS Docker
# Desktop the numbers are dominated by VM networking jitter — see README).
set -euo pipefail
cd "$(dirname "$0")/../.."   # repo root

COMPOSE="docker compose -f solution/docker-compose.yml"
$COMPOSE up -d --build

echo "waiting for /ready ..."
for i in $(seq 1 60); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' http://localhost:9999/ready || true)" = "200" ] && break
  sleep 1
done

# Build a payloads file from a consistent test (or the committed test-data.json).
SRC=/tmp/detecta-consistent-test.json
[ -f "$SRC" ] || SRC=test/test-data.json
python3 -c "import json;d=json.load(open('$SRC'))['entries'];open('/tmp/payloads.json','w').write(json.dumps([e['request'] for e in d[:8000]]))"

cat > /tmp/load.js <<'JS'
import http from 'k6/http';
import { SharedArray } from 'k6/data';
const BASE = __ENV.BASE || 'http://localhost:9999';
const bodies = new SharedArray('b', () => JSON.parse(open('/tmp/payloads.json')).map(p => JSON.stringify(p)));
export const options = {
  scenarios: { load: { executor: 'ramping-arrival-rate', startRate: 50, timeUnit: '1s',
    preAllocatedVUs: 150, maxVUs: 250, stages: [ {duration:'15s',target:1200}, {duration:'30s',target:1200} ] } },
  summaryTrendStats: ['avg','p(50)','p(90)','p(99)','p(99.9)','max'],
};
const params = { headers: { 'Content-Type': 'application/json' } };
export default function () { http.post(`${BASE}/fraud-score`, bodies[(Math.random()*bodies.length)|0], params); }
JS

NET=$(docker network ls --format '{{.Name}}' | grep rinha | head -1)
echo "running k6 inside the docker network (avoids the macOS host hop)..."
docker run --rm --network "$NET" -e BASE=http://lb:9999 \
  -v /tmp/load.js:/tmp/load.js -v /tmp/payloads.json:/tmp/payloads.json \
  grafana/k6 run /tmp/load.js
