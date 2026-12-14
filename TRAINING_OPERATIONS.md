# Qwixx AI — training and deployment

## Improvements

- **Rules:** White-dice decisions are resolved for every player before a row lock closes the color. Two players may lock the same color in the same shared phase. The browser simulator follows the same delayed-closure rule.
- **Recovery:** The SQLite `training.sqlite3` database stores seed, move trace, source and scores. At startup the most recent 100 deterministic game logs are replayed into the experience buffer. Earlier logs remain stored, but are not loaded into RAM.
- **Learning:** Double DQN, proportional TD-error prioritized replay with importance weighting, adaptive epsilon, and 192-game seat-rotated comparisons against heuristic opponents. Champion promotion requires at least 3 percentage points better win share on the fixed evaluation set than the current champion. This is a practical threshold, **not a statistical confidence interval**.
- **Concurrency:** One model-training thread and 1–4 central rollout threads, configured using `QWIXX_CENTRAL_WORKERS` (default 2). Browsers can contribute via dedicated Web Workers.
- **Playing:** Choose Beginner (random), Intermediate (heuristic), Advanced (exploratory model) or Champion (greedy model). Before a champion is trained, Advanced and Champion use the heuristic fallback. The move analysis shows immediate score and permanently skipped numbers; it is not a faithful explanation of neural-network internal reasoning.
- **Operations:** Training pause/resume, manual checkpoint and rollback to best model are exposed through an administrator API.

## Interactive QNAP settings

For the web game, keep browser-generated training enabled but disable central
server rollouts. The trainer consumes browser submissions in short background
bursts and heavy promotion evaluation waits until no game has been active for
the configured idle window.

```env
QWIXX_TRAINING_ENABLED=true
QWIXX_CENTRAL_WORKERS=0
QWIXX_BROWSER_TRAINING_ENABLED=true
QWIXX_INFERENCE_ONLY=false
QWIXX_TORCH_THREADS=1
QWIXX_MAX_BROWSER_WORKERS=2
QWIXX_TRAINING_UPDATES_PER_CYCLE=1
QWIXX_TRAINING_CYCLE_SLEEP=0.20
QWIXX_CHECKPOINT_IDLE_SECONDS=120
```

Do not use YAML syntax such as `QWIXX_TORCH_THREADS: "2"` inside an
`.env` file. Environment files use `NAME=value`.

## Deploy on QNAP

```sh
git pull origin main
docker compose up -d --build
docker compose logs -f qwixx
```

The `./runs` directory is persistent. Back it up before upgrading. SQLite WAL means that a live backup must include the WAL and SHM files or use SQLite's backup API. The container has a 2 GB memory limit; reduce worker count if memory pressure occurs.

## Administrator controls

Set a strong `QWIXX_ADMIN_TOKEN` in the container environment (for example via a QNAP secret). Without it, the admin API is disabled.

```sh
curl -X POST http://localhost:8765/api/admin \
  -H 'Content-Type: application/json' \
  -H "X-Admin-Token: $QWIXX_ADMIN_TOKEN" \
  -d '{"command":"pause"}'
```

Supported commands: `pause`, `resume`, `checkpoint`, `rollback`. Rollback restores the best-model weights and resets the Adam optimizer; it does not delete historical games. The admin token must not be embedded in browser JavaScript.

## Security

Browser training requires a signed-in player. Each ticket belongs to its issuing address and login session. Signing out or changing addresses requires a new job. Each account and address has a limit of 600 training requests per minute. Setting `QWIXX_WORKER_TOKEN` restricts jobs and uploads to API clients with that credential. Keep the application behind an authenticated proxy or on a trusted LAN.

## Validation

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
python -m compileall -q qwixx_ai tests
docker build -t qwixx-ai:test .
```

The test suite covers rules, replay restoration, TD replay alignment, AI difficulty selection, training pause, central rollout and a deterministic JavaScript-to-Python browser game replay (when Node.js is available). GitHub Actions runs tests, compilation and Docker build on pushes and PRs.

## Limitations and follow-up

Full Python/JavaScript state-by-state property-based parity, statistically significant paired champion evaluation, safe online SQLite snapshots, distributed browser authentication and full RNG state recovery remain future improvements. No automatic version tags or releases are created.
