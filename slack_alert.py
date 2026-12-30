import argparse
import json
import os
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from run_history import DEFAULT_HISTORY_DB, drift_status, recent_monitoring_runs


def main():
    parser = argparse.ArgumentParser(description="Send ModelGuard alerts to Slack.")
    parser.add_argument("run", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--link", required=True)
    args = parser.parse_args()
    webhook = os.getenv("SLACK_WEBHOOK_URL")
    if not webhook:
        print("Slack alerts are disabled because SLACK_WEBHOOK_URL is unset.")
        return

    endpoint = urlsplit(webhook)
    if endpoint.scheme != "https" or endpoint.netloc != "hooks.slack.com":
        parser.error("Use an HTTPS Slack incoming webhook URL.")

    run = json.loads(args.run.read_text(encoding="utf-8"))
    if args.baseline:
        comparison = run["comparison"]
        if comparison["status"] == "PASS":
            return
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        message = (
            f"{comparison['status']} · {len(comparison['regressions'])} regressions · "
            f"category accuracy {baseline['category_accuracy']:.1%} → "
            f"{run['category_accuracy']:.1%}"
        )
    else:
        rows = recent_monitoring_runs(DEFAULT_HISTORY_DB.resolve(), run)
        message = drift_status(rows)
        if not message.startswith("Drift warning"):
            return

    payload = json.dumps({"text": f"ModelGuard AI · {message}\n<{args.link}|View workflow and results>"}).encode()
    request = Request(webhook, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=15) as response:
            if response.read().strip() != b"ok":
                parser.exit(1, "Slack did not acknowledge the alert.\n")
    except URLError:
        parser.exit(1, "Slack webhook delivery failed.\n")
    print("Slack alert sent.")


if __name__ == "__main__":
    main()
