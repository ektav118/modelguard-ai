import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path

from deepeval.metrics import GEval
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams
from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI

HF_URL = "https://router.huggingface.co/v1"


class HuggingFaceJudge(DeepEvalBaseLLM):
    def __init__(self, token, model_name):
        self.model_name = model_name
        super().__init__(model=model_name)
        self.client = OpenAI(base_url=HF_URL, api_key=token, timeout=60)
        self.async_client = AsyncOpenAI(base_url=HF_URL, api_key=token, timeout=60)

    def load_model(self):
        return self.model_name

    def get_model_name(self):
        return self.model_name

    def messages(self, prompt, schema):
        if schema is not None:
            prompt += (
                "\nReturn only a JSON object matching this schema:\n"
                + json.dumps(schema.model_json_schema())
            )
        return [{"role": "user", "content": prompt}]

    def parse_response(self, response, schema):
        content = (response.choices[0].message.content or "").strip()
        if schema is None:
            return content
        if content.startswith("```") and content.endswith("```"):
            content = content.partition("\n")[2][:-3].strip()
        return schema.model_validate_json(content)

    def generate(self, prompt, schema=None):
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=self.messages(prompt, schema),
        )
        return self.parse_response(response, schema)

    async def a_generate(self, prompt, schema=None):
        response = await self.async_client.chat.completions.create(
            model=self.model_name,
            messages=self.messages(prompt, schema),
        )
        return self.parse_response(response, schema)


async def score_results(token, judge_model, results, cases, concurrency):
    judge = HuggingFaceJudge(token, judge_model)
    limit = asyncio.Semaphore(concurrency)

    async def score(row):
        case_id = row["id"]
        if row["actual"] is None:
            return {"id": case_id, "score_1_to_5": None, "reason": "Invalid classifier output."}

        metric = GEval(
            name="Support email summary quality",
            evaluation_steps=[
                "Use Input as the source email. Check that Actual Output is faithful to it.",
                "Check that Actual Output captures the primary issue or request in Expected Output.",
                "Accept equivalent wording. Penalize invented facts and missing key details.",
            ],
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            model=judge,
            async_mode=True,
        )

        async with limit:
            await metric.a_measure(LLMTestCase(
                input=cases[case_id]["email"],
                actual_output=row["actual"]["summary"],
                expected_output=cases[case_id]["summary"],
            ))
        value = round(1 + 4 * metric.score, 2)
        print(f"{case_id}: {value:.2f}/5")
        return {"id": case_id, "score_1_to_5": value, "reason": metric.reason}

    tasks = [asyncio.create_task(score(row)) for row in results]
    try:
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await judge.async_client.close()
        judge.client.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", help="Score just this case ID")
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1.")

    load_dotenv()
    token = os.getenv("HF_TOKEN")
    judge_model = os.getenv("HF_JUDGE_MODEL") or os.getenv("HF_MODEL")
    if not token or not judge_model:
        parser.error("Set HF_TOKEN and HF_MODEL in .env.")

    raw_dataset = args.dataset.read_bytes()
    run = json.loads(args.run.read_text(encoding="utf-8"))
    if hashlib.sha256(raw_dataset).hexdigest() != run["dataset_hash"]:
        parser.error("Use the same dataset file that produced this run.")

    cases = {case["id"]: case for case in json.loads(raw_dataset)["cases"]}
    results = [row for row in run["cases"] if not args.case or row["id"] == args.case]
    if not results:
        parser.error(f"Case {args.case!r} was not found in the run.")

    scores = asyncio.run(score_results(token, judge_model, results, cases, args.concurrency))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "source_run": str(args.run),
        "judge_model": judge_model,
        "scores": scores,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()