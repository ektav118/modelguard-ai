# modelguard-ai

[Live regression demo](https://ektav118.github.io/modelguard-ai/) · [60-case CI demo](https://github.com/ektav118/modelguard-ai/pull/3) · [Narrated walkthrough](https://ektav118.github.io/modelguard-ai/walkthrough.mp4)

ModelGuard evaluates a support-email classifier against versioned cases and
reports which cases regress when a prompt changes. Hugging Face runs inference,
DeepEval scores summary quality, and GitHub Actions runs the category check.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set `HF_TOKEN` and `HF_MODEL` in a local `.env` file. Then evaluate the baseline
and candidate against the same dataset and model.

```bash
python evaluate.py --prompt prompts/v1.yaml --dataset data/golden-v1.json --out runs/baseline-golden.json
python evaluate.py --prompt prompts/active.yaml --dataset data/golden-v1.json --baseline runs/baseline-golden.json --out runs/candidate-golden.json
python report.py --baseline runs/baseline-golden.json --candidate runs/candidate-golden.json --history-db runs/history.sqlite3 --out runs/site/golden.html
```

The evaluator warns on a category accuracy drop greater than 3 percentage points
and fails on a drop greater than 8. Override those defaults with `--warn-drop`
and `--fail-drop`. A completed failing comparison still writes its JSON report.
The evaluator and summary scorer default to four concurrent requests. Use
`--concurrency 1` to run serially when troubleshooting rate limits.
The published report and monitoring use the 60-case dataset in
`data/golden-v2.json`. The narrated walkthrough uses the original 12-case
comparison to illustrate the detection flow. Both datasets are AI-generated
and can be reviewed by humans against the expected categories and reference
summaries.
See the [dataset review](DATASET_REVIEW.md) for routing decisions and reference
summary suggestions.

The [three-minute walkthrough script](WALKTHROUGH.md) covers the regression,
summary scores, and monitoring setup.

## Prompts and pull requests

Prompt YAML accepts an optional ISO 8601 `timestamp` and an `examples` list.
Each example contains an `email`, `category`, and `summary`. Use examples that
are separate from the evaluation cases.

The required PR workflow runs category checks across all 60 cases and comments
with the result and a link to the HTML report. The report includes informational
DeepEval summary scores when judging succeeds. The optional GitHub Actions
variable `HF_JUDGE_MODEL` selects a separate judge. It defaults to `HF_MODEL`.

## Monitoring and alerts

**ModelGuard monitoring** evaluates the active prompt on `main` daily at
15:23 UTC and can also run on demand. It stores SQLite history on a dedicated
`modelguard-monitoring-history` branch. The first run can migrate the earlier
Actions cache. The history contains run metadata and aggregate scores.
The seven-run drift check uses the same prompt, dataset, and model. The starting
threshold is 95%. Use `python run_history.py list` to inspect local history.
To enable Slack delivery, add the repository Actions secret
`SLACK_WEBHOOK_URL` for your channel's incoming webhook.

## Docker

```bash
mkdir -p runs
docker build -t modelguard-ai .
docker run --rm --env-file .env -v "$PWD/runs:/app/runs" modelguard-ai \
  --prompt prompts/active.yaml --dataset data/golden-v1.json --out runs/docker-run.json
```
