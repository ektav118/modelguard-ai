import argparse
import json
from html import escape
from pathlib import Path


def load_run(path):
    return json.loads(path.read_text(encoding="utf-8"))


def show_output(output):
    if output is None:
        return "Invalid classifier output"
    return f"{output['category']} — {output['summary']}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    baseline = load_run(args.baseline)
    candidate = load_run(args.candidate)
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
    status = escape(comparison["status"])
    model = escape(candidate["model"])
    dataset = escape(candidate["dataset"])
    old_prompt = escape(baseline["prompt"])
    new_prompt = escape(candidate["prompt"])
    delta = comparison["change_percentage_points"]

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
    </section>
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