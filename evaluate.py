import argparse
import asyncio
import json
import os
import statistics
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Literal

import yaml
from dotenv import load_dotenv
from openai import APIError, AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from run_history import DEFAULT_HISTORY_DB, record_runs

Category = Literal["billing", "technical", "account", "general"]


class Classification(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    category: Category
    summary: str = Field(min_length=1)


class PromptExample(Classification):
    email: str = Field(min_length=1)


class PromptConfig(BaseModel):
    version: str = Field(min_length=1)
    system: str = Field(min_length=1)
    timestamp: datetime | None = None
    examples: list[PromptExample] = Field(default_factory=list)


class Case(Classification):
    id: str = Field(min_length=1)
    email: str = Field(min_length=1)
    expected_difficulty: str
    notes: str


class Dataset(BaseModel):
    version: str
    cases: list[Case] = Field(min_length=1)


async def classify(client, model, prompt, email):
    messages = [{"role": "system", "content": prompt.system}]
    for example in prompt.examples:
        messages.extend([
            {"role": "user", "content": example.email},
            {"role": "assistant", "content": example.model_dump_json(exclude={"email"})},
        ])
    messages.append({"role": "user", "content": email})
    started = perf_counter()
    response = await client.chat.completions.create(
        model=model,
        messages=messages,
    )
    latency_ms = round((perf_counter() - started) * 1000)
    raw = response.choices[0].message.content or ""
    usage = response.usage.model_dump() if response.usage else None
    return raw, latency_ms, usage, response.model


async def classify_cases(token, model, prompt, cases, concurrency):
    limit = asyncio.Semaphore(concurrency)
    async with AsyncOpenAI(
        base_url="https://router.huggingface.co/v1",
        api_key=token,
        timeout=60,
        max_retries=1,
    ) as client:
        async def classify_case(case):
            async with limit:
                try:
                    return await classify(client, model, prompt, case.email)
                except APIError as error:
                    status = getattr(error, "status_code", "connection error")
                    raise RuntimeError(f"Inference failed for {case.id} ({status}).") from error

        tasks = [asyncio.create_task(classify_case(case)) for case in cases]
        try:
            return await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--history-db", type=Path, default=DEFAULT_HISTORY_DB)
    parser.add_argument("--warn-drop", type=float, default=3)
    parser.add_argument("--fail-drop", type=float, default=8)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1.")
    if not 0 <= args.warn_drop <= args.fail_drop <= 100:
        parser.error("Thresholds must satisfy 0 <= warn-drop <= fail-drop <= 100.")

    load_dotenv()
    token, model = os.getenv("HF_TOKEN"), os.getenv("HF_MODEL")
    if not token or not model:
        parser.error("Set HF_TOKEN and HF_MODEL in .env.")

    dataset_bytes = args.dataset.read_bytes()
    dataset = Dataset.model_validate_json(dataset_bytes)
    dataset_hash = sha256(dataset_bytes).hexdigest()
    prompt_bytes = args.prompt.read_bytes()
    prompt = PromptConfig.model_validate(yaml.safe_load(prompt_bytes))
    case_ids = {case.id for case in dataset.cases}
    if len(case_ids) != len(dataset.cases):
        parser.error("The dataset contains duplicate case IDs.")

    baseline_rows = {}
    if args.baseline:
        baseline = json.loads(args.baseline.read_text())
        baseline_rows = {row["id"]: row for row in baseline["cases"]}
        if (
            baseline["dataset_hash"] != dataset_hash
            or baseline["model"] != model
            or baseline_rows.keys() != case_ids
        ):
            parser.error("Use a baseline from the same dataset and model.")

    try:
        responses = asyncio.run(
            classify_cases(token, model, prompt, dataset.cases, args.concurrency)
        )
    except RuntimeError as error:
        parser.exit(2, f"{error} Retry the run.\n")

    rows = []
    for case, (raw, latency_ms, usage, served_model) in zip(dataset.cases, responses):
        try:
            actual = Classification.model_validate_json(raw)
        except ValidationError:
            actual = None

        rows.append({
            "id": case.id,
            "expected": {"category": case.category, "summary": case.summary},
            "actual": actual.model_dump() if actual else None,
            "passed": actual is not None and actual.category == case.category,
            "invalid_output": actual is None,
            "raw_output": raw,
            "latency_ms": latency_ms,
            "usage": usage,
            "served_model": served_model,
        })

    accuracy = statistics.mean(row["passed"] for row in rows)
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "prompt": prompt.version,
        "prompt_timestamp": prompt.timestamp.isoformat() if prompt.timestamp else None,
        "prompt_hash": sha256(prompt_bytes).hexdigest(),
        "dataset": dataset.version,
        "dataset_hash": dataset_hash,
        "model": model,
        "category_accuracy": accuracy,
        "cases": rows,
    }

    exit_code = 0
    print(f"{prompt.version} category accuracy: {accuracy:.1%}")
    if args.baseline:
        previous_passes = sum(row["passed"] for row in baseline_rows.values())
        current_passes = sum(row["passed"] for row in rows)
        change_pp = 100 * (current_passes - previous_passes) / len(rows)
        regressions = [
            row["id"] for row in rows
            if baseline_rows[row["id"]]["passed"] and not row["passed"]
        ]
        improvements = [
            row["id"] for row in rows
            if not baseline_rows[row["id"]]["passed"] and row["passed"]
        ]
        status = (
            "FAIL" if change_pp < -args.fail_drop
            else "WARN" if change_pp < -args.warn_drop
            else "PASS"
        )
        result["comparison"] = {
            "status": status,
            "change_percentage_points": change_pp,
            "regressions": regressions,
            "improvements": improvements,
        }
        print(f"{status} | {change_pp:+.1f} pp | regressions: {regressions}")
        exit_code = int(status == "FAIL")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved {args.out}")
    record_runs(args.history_db, [result])
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
