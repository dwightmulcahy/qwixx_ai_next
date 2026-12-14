# Distributed Qwixx AI

The container continuously runs simulated games and trains a shared DQN in a background thread. Browsers can opt in to generate additional games locally using JavaScript. Completed action histories are uploaded and replayed against server-issued dice; only legal, completed games enter the central replay buffer. All training and checkpoints live in the central container's mounted `runs` directory.

## Deploy

```bash
mkdir -p runs
sudo chown -R 10001:10001 runs
docker compose up -d --build
```

Visit `http://YOUR_NAS_IP:8765` and click **Start browser training** on as many computers as desired. The central container trains even with no browsers connected. Browser contributions stop when the tab is closed or suspended. Check `GET /api/stats` for contributions and learning metrics. Models are saved as `runs/latest.pt` and `runs/best.pt`, with `runs/metrics.jsonl` for historical metrics.

## Important limitations

- Browser clients run heuristic/exploration game rollouts; **neural network optimization happens centrally**, not in the browser. The server's learner mixes browser experience with centrally generated experience.
- Browser work is opt-in, only while the tab is open. Browser clients do not download model weights, so they are experience generators rather than policy actors.
- The web game itself currently uses heuristic opponents; new model checkpoints are **not automatically loaded into the interactive game**.
- Browser training is subject to throttling and tab suspension. One browser sends one game at a time.
- A single browser game session is shared among visitors. Multi-user independent play sessions are not implemented.
- Sign in before starting browser training. Jobs and uploads require a live player session. Setting `QWIXX_WORKER_TOKEN` restricts training to API clients sending `X-Worker-Token` and disables bundled browser contributions.
- The Qwixx rules engine is experimental and has not been certified against all official edge cases.
- The in-memory replay buffer is not durable; completed model checkpoints and metrics are persistent. A container restart clears replay experience.
- The current trainer has no explicit CPU throttling other than PyTorch thread count and a short pause per rollout.

## Training dashboard and account email

Run `docker compose up -d --build` to start the **distributed** server.
The standalone `python -m qwixx_ai.web` command is a local game-only server;
it does not start central training or account statistics. Open
`http://YOUR_NAS_IP:8765/training` for the training dashboard. The
distributed server automatically starts its learner and central rollout
workers unless training has been paused. Inspect `/api/stats` for
`paused`, `uptime_seconds`, `central_games`, `browser_games`, and
`updates`; compare counters a minute apart to confirm progress.

For player sign-in emails, put the same shared SMTP settings used by
Logwatcher in the local `.env` file beside `compose.yaml`:

```dotenv
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=your.gmail.addr.here@gmail.com
SMTP_PASS=your-gmail-app-password
```

Compose loads that `.env` directly into the Qwixx container. Player
email uses authenticated SMTP with STARTTLS on port 587; `SMTP_USER` is
also the From address. For Gmail, use an App Password for `SMTP_PASS`,
not the normal account password. Legacy `QWIXX_SMTP_*`, `GMAIL_ID`, and
`GMAIL_TOKEN` values are not used for player-email delivery, avoiding a
second credential layer that can silently override known-good settings.
After changing `.env`, recreate the container using
`docker compose up -d --build --force-recreate`.
Never post passwords, tokens, or full environment dumps in bug reports.
