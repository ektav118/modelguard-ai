import argparse
import json
from html import escape
from pathlib import Path
from statistics import mean

from run_history import DEFAULT_DRIFT_THRESHOLD, drift_status, recent_monitoring_runs


def load_run(path):
    return json.loads(path.read_text(encoding="utf-8"))


def show_output(output):
    if output is None:
        return "Invalid classifier output"
    return f"{output['category']} — {output['summary']}"


def render_history(runs, threshold):
    status = drift_status(runs, threshold)

    bars = "".join(
        f'<li><time>{escape(created_at)}</time> '
        f'<meter min="0" max="1" value="{accuracy}" aria-label="Category accuracy"></meter> '
        f'<strong>{accuracy:.1%}</strong></li>'
        for created_at, accuracy in runs
    )
    chart = f"<ol>{bars}</ol>" if bars else "<p>No matching monitoring runs yet.</p>"
    if len(runs) > 1:
        points = " ".join(
            f"{20 + index * 600 / (len(runs) - 1):.1f},{130 - accuracy * 110:.1f}"
            for index, (_, accuracy) in enumerate(runs)
        )
        cutoff = 130 - threshold * 110
        chart = f"""
          <svg viewBox="0 0 640 150" width="640" style="max-width:100%;height:auto"
               role="img" aria-label="Accuracy trend ordered from oldest to newest">
            <line x1="20" x2="620" y1="{cutoff:.1f}" y2="{cutoff:.1f}"
                  stroke="#a35b00" stroke-dasharray="6 5"/>
            <polyline points="{points}" fill="none" stroke="#2055a5" stroke-width="3"/>
          </svg>
          <p>Dashed line marks the configured drift threshold.</p>
          {chart}
        """
    return f"""
    <section class="card" aria-labelledby="history">
      <h2 id="history">Category accuracy history</h2>
      <p>{status}</p>
      {chart}
    </section>
    """


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline-summaries", type=Path)
    parser.add_argument("--candidate-summaries", type=Path)
    parser.add_argument("--history-db", type=Path)
    parser.add_argument("--drift-threshold", type=float, default=DEFAULT_DRIFT_THRESHOLD)
    args = parser.parse_args()
    if not 0 <= args.drift_threshold <= 1:
        parser.error("--drift-threshold must be between 0 and 1.")
    if args.history_db and not args.history_db.is_file():
        parser.error(f"No run history found at {args.history_db}.")

    baseline = load_run(args.baseline)
    candidate = load_run(args.candidate)
    history_panel = ""
    if args.history_db:
        runs = recent_monitoring_runs(args.history_db.resolve(), baseline)
        history_panel = render_history(runs, args.drift_threshold)
    old_cases = {case["id"]: case for case in baseline["cases"]}
    new_cases = {case["id"]: case for case in candidate["cases"]}

    if (
        baseline["dataset_hash"] != candidate["dataset_hash"]
        or baseline["model"] != candidate["model"]
        or old_cases.keys() != new_cases.keys()
    ):
        parser.error("Use runs from the same dataset and model.")

    comparison = candidate.get("comparison")
    if comparison is None:
        parser.error("Generate the candidate with evaluate.py --baseline.")

    rows = []
    for case_id, old_case in old_cases.items():
        new_case = new_cases[case_id]
        if old_case["passed"] == new_case["passed"]:
            continue

        change = "Regression" if old_case["passed"] else "Improvement"
        cells = [
            case_id,
            change,
            show_output(new_case["expected"]),
            show_output(old_case["actual"]),
            show_output(new_case["actual"]),
        ]
        rows.append("<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in cells) + "</tr>")

    table_rows = "".join(rows) or '<tr><td colspan="5">No cases changed status.</td></tr>'
    category_rows = []
    categories = sorted({row["expected"]["category"] for row in new_cases.values()})
    for category in categories:
        ids = [case_id for case_id, row in new_cases.items()
               if row["expected"]["category"] == category]
        old_accuracy = mean(old_cases[case_id]["passed"] for case_id in ids)
        new_accuracy = mean(new_cases[case_id]["passed"] for case_id in ids)
        delta_pp = 100 * (new_accuracy - old_accuracy)
        category_rows.append(
            f"<tr><th scope='row'>{escape(category)}</th><td>{len(ids)}</td>"
            f"<td>{old_accuracy:.1%}</td><td>{new_accuracy:.1%}</td><td>{delta_pp:+.1f} pp</td></tr>"
        )
    category_table = "".join(category_rows)
    status = escape(comparison["status"])
    model = escape(candidate["model"])
    dataset = escape(candidate["dataset"])
    old_prompt = escape(baseline["prompt"])
    new_prompt = escape(candidate["prompt"])
    delta = comparison["change_percentage_points"]
    baseline_time = escape(baseline["created_at"])
    candidate_time = escape(candidate["created_at"])

    summary_panel = ""
    if args.baseline_summaries or args.candidate_summaries:
        if not (args.baseline_summaries and args.candidate_summaries):
            parser.error("Provide both summary score files.")

        old_summary = load_run(args.baseline_summaries)
        new_summary = load_run(args.candidate_summaries)

        for scores, run_path in (
            (old_summary, args.baseline),
            (new_summary, args.candidate),
        ):
            if Path(scores["source_run"]).resolve() != run_path.resolve():
                parser.error("Each summary file must match its evaluation run.")

        if old_summary["judge_model"] != new_summary["judge_model"]:
            parser.error("Compare summary scores from the same judge model.")

        old_scores = {
            row["id"]: row["score_1_to_5"] for row in old_summary["scores"]
        }
        new_scores = {
            row["id"]: row["score_1_to_5"] for row in new_summary["scores"]
        }
        if old_scores.keys() != old_cases.keys() or new_scores.keys() != new_cases.keys():
            parser.error("Each summary file must include every case in its run.")

        paired_ids = [
            case_id for case_id in old_cases
            if old_scores[case_id] is not None and new_scores[case_id] is not None
        ]

        summary_details = "<p>No cases received a score in both runs.</p>"
        if paired_ids:
            old_mean = mean(old_scores[case_id] for case_id in paired_ids)
            new_mean = mean(new_scores[case_id] for case_id in paired_ids)

            changed = []
            for case_id in paired_ids:
                old_score = old_scores[case_id]
                new_score = new_scores[case_id]
                if old_score != new_score:
                    changed.append(
                        f"<li>{escape(case_id)}: "
                        f"{old_score:.2f}/5 → {new_score:.2f}/5</li>"
                    )

            changes_html = (
                "<ul>" + "".join(changed) + "</ul>"
                if changed else "<p>No paired scores changed.</p>"
            )
            summary_details = f"""
              <p>Baseline <strong>{old_mean:.2f}/5</strong>
                 · Candidate <strong>{new_mean:.2f}/5</strong></p>
              <p>Scored in both runs: {len(paired_ids)} of {len(old_cases)} cases</p>
              {changes_html}
            """

        summary_panel = f"""
          <section class="card" aria-labelledby="summary-quality">
            <h2 id="summary-quality">Summary quality</h2>
            <p>Judge model: {escape(old_summary["judge_model"])}</p>
            {summary_details}
          </section>
        """

    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ModelGuard AI</title>
  <style>
    body {{ font: 16px system-ui, sans-serif; margin: 0; background: #f5f7fb; color: #17203a; }}
    main {{ max-width: 1080px; margin: 3rem auto; padding: 0 1rem; }}
    .card {{ background: white; border: 1px solid #dce2ef; border-radius: 12px;
             padding: 1rem 1.25rem; margin: 1rem 0; overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ padding: .75rem; text-align: left; vertical-align: top;
              border-bottom: 1px solid #dce2ef; }}
  </style>
</head>
<body>
  <main>
    <h1>ModelGuard AI</h1>
    <p>{dataset} · {model}</p>
    <section class="card" aria-labelledby="accuracy">
      <h2 id="accuracy">Category accuracy</h2>
      <p><strong>{status}</strong> · {delta:+.1f} percentage points</p>
      <p>{old_prompt} baseline: <strong>{baseline["category_accuracy"]:.1%}</strong>
         · {new_prompt} candidate: <strong>{candidate["category_accuracy"]:.1%}</strong></p>
      <p>Baseline run <time>{baseline_time}</time> · Candidate run <time>{candidate_time}</time></p>
    </section>
    <section class="card" aria-labelledby="categories">
      <h2 id="categories">Accuracy by category</h2>
      <table>
        <thead><tr><th>Category</th><th>Cases</th><th>Baseline</th><th>Candidate</th><th>Change</th></tr></thead>
        <tbody>{category_table}</tbody>
      </table>
    </section>
{summary_panel.strip()}
{history_panel.strip()}
    <section class="card" aria-labelledby="changes">
      <h2 id="changes">Cases that changed status</h2>
      <table>
        <thead>
          <tr><th>Case</th><th>Change</th><th>Expected</th><th>Baseline</th><th>Candidate</th></tr>
        </thead>
        <tbody>{table_rows}</tbody>
      </table>
    </section>
  </main>
</body>
</html>
"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
