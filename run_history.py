import argparse
import json
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from statistics import mean

DEFAULT_HISTORY_DB = Path("runs/history.sqlite3")
DRIFT_WINDOW = 7
DEFAULT_DRIFT_THRESHOLD = 0.95


def recent_monitoring_runs(database, baseline):
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
        rows = connection.execute("""
            SELECT created_at, category_accuracy
            FROM evaluation_runs
            WHERE dataset_hash = ? AND model = ? AND prompt_hash = ? AND status IS NULL
            ORDER BY created_at DESC, run_id DESC
            LIMIT ?
        """, (baseline["dataset_hash"], baseline["model"], baseline["prompt_hash"], DRIFT_WINDOW))
        return list(reversed(rows.fetchall()))


def drift_status(runs, threshold=DEFAULT_DRIFT_THRESHOLD):
    if len(runs) < DRIFT_WINDOW:
        return f"Waiting for {DRIFT_WINDOW} comparable runs ({len(runs)} recorded)."
    average = mean(accuracy for _, accuracy in runs)
    label = "Drift warning" if average < threshold else "Within threshold"
    return f"{label} · {DRIFT_WINDOW}-run average {average:.1%} · threshold {threshold:.1%}"


def record_runs(database, runs):
    records = []
    for run in runs:
        serialized = json.dumps(run, sort_keys=True, ensure_ascii=False)
        records.append((
            sha256(serialized.encode("utf-8")).hexdigest(),
            run["created_at"],
            run["dataset"],
            run["dataset_hash"],
            run["model"],
            run["prompt"],
            run["prompt_hash"],
            run["category_accuracy"],
            len(run["cases"]),
            run.get("comparison", {}).get("status"),
        ))

    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS evaluation_runs (
                run_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                dataset TEXT NOT NULL,
                dataset_hash TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt TEXT NOT NULL,
                prompt_hash TEXT NOT NULL,
                category_accuracy REAL NOT NULL,
                case_count INTEGER NOT NULL,
                status TEXT
            )
        """)
        cursor = connection.executemany("""
            INSERT INTO evaluation_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO NOTHING
        """, records)
        return cursor.rowcount


def main():
    parser = argparse.ArgumentParser(description="Import or list evaluation history.")
    parser.add_argument("--db", type=Path, default=DEFAULT_HISTORY_DB)
    commands = parser.add_subparsers(dest="command", required=True)
    import_command = commands.add_parser("import")
    import_command.add_argument("results", type=Path, nargs="+")
    commands.add_parser("list")
    drift_command = commands.add_parser("drift")
    drift_command.add_argument("run", type=Path)
    drift_command.add_argument("--threshold", type=float, default=DEFAULT_DRIFT_THRESHOLD)
    args = parser.parse_args()

    if args.command == "import":
        runs = [json.loads(path.read_text(encoding="utf-8")) for path in args.results]
        count = record_runs(args.db, runs)
        print(f"Added {count} run(s) to {args.db}.")
        return

    if not args.db.is_file():
        parser.error(f"No run history found at {args.db}.")
    if args.command == "drift":
        if not 0 <= args.threshold <= 1:
            parser.error("--threshold must be between 0 and 1.")
        run = json.loads(args.run.read_text(encoding="utf-8"))
        rows = recent_monitoring_runs(args.db.resolve(), run)
        print(drift_status(rows, args.threshold))
        return

    with closing(sqlite3.connect(args.db)) as connection:
        rows = connection.execute("""
            SELECT created_at, dataset, model, prompt, category_accuracy, case_count, status
            FROM evaluation_runs
            ORDER BY created_at DESC, run_id DESC
        """)
        for created, dataset, model, prompt, accuracy, count, status in rows:
            print(
                f"{created} | {dataset} | {model} | {prompt} | "
                f"{accuracy:.1%} across {count} cases | {status or 'baseline'}"
            )


if __name__ == "__main__":
    main()
