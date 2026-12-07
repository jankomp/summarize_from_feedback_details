from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import socket
import time
import urllib.error
import urllib.request
from collections import defaultdict

import yaml
from pathlib import Path
from typing import Any

def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data or {}


def set_seed(seed: int) -> None:
    random.seed(seed)


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


DEFAULT_PAIRS = ("residual:naive", "residual:sft", "naive:sft")


def response_text(response: dict[str, Any]) -> str:
    if isinstance(response.get("output_text"), str):
        return response["output_text"]
    chunks = []
    for item in response.get("output", []):
        for content in item.get("content", []):
            if content.get("type") in {"output_text", "text"}:
                chunks.append(content.get("text", ""))
    return "\n".join(chunks)


def call_openai_judge(prompt: str, model: str, timeout: int, max_retries: int) -> dict[str, Any]:
    openai_key = os.environ.get("OPENAI_API_KEY")
    aalto_key = os.environ.get("AALTO_OPENAI_API_KEY")
    if aalto_key:
        url = "https://aalto-openai-apigw.azure-api.net/v1/openai/responses"
        headers = {
            "Ocp-Apim-Subscription-Key": aalto_key,
            "Content-Type": "application/json",
        }
        provider = "aalto"
        # The Aalto APIM gateway follows the local helper pattern used in this
        # project environment: responses.create(model=..., input=...). Some
        # public Responses API parameters are not accepted by every deployment.
        payload = {"model": model, "input": prompt}
    elif openai_key:
        url = "https://api.openai.com/v1/responses"
        headers = {
            "Authorization": f"Bearer {openai_key}",
            "Content-Type": "application/json",
        }
        provider = "openai"
        payload = {
            "model": model,
            "input": prompt,
            "temperature": 0,
            "text": {"format": {"type": "json_object"}},
        }
    else:
        raise RuntimeError("Neither AALTO_OPENAI_API_KEY nor OPENAI_API_KEY is set")

    data = json.dumps(payload).encode("utf-8")

    last_error = None
    for attempt in range(max_retries):
        request = urllib.request.Request(
            url,
            data=data,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as handle:
                raw = handle.read().decode("utf-8")
            response = json.loads(raw)
            text = response_text(response).strip()
            return json.loads(text)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:2000]
            if exc.code == 400 and ("content_filter" in body or "ContentFiltered" in body):
                return {
                    "winner": "tie",
                    "faithfulness": "tie",
                    "coverage": "tie",
                    "conciseness": "tie",
                    "reason": "content_filter",
                }
            last_error = f"HTTP {exc.code}: {body}"
            if attempt == max_retries - 1:
                break
            time.sleep(2**attempt)
        except (
            urllib.error.URLError,
            TimeoutError,
            socket.timeout,
            http.client.RemoteDisconnected,
            ConnectionResetError,
            json.JSONDecodeError,
        ) as exc:
            last_error = exc
            if attempt == max_retries - 1:
                break
            time.sleep(2**attempt)
    raise RuntimeError(f"{provider} judge request failed after {max_retries} attempts: {last_error}")


def judge_prompt(source: str, response_a: str, response_b: str) -> str:
    return (
        "You are an expert evaluator for Reddit TL;DR summarization. "
        "You will compare two candidate summaries for the same Reddit post.\n\n"
        "Choose the better summary for a human reader using this priority order:\n"
        "1. Faithfulness: no hallucinated facts, no contradicted facts.\n"
        "2. Coverage: captures the central situation and important constraints.\n"
        "3. Concision: avoids repetition, boilerplate, and irrelevant details.\n"
        "4. Clarity: readable as a TL;DR summary.\n\n"
        "Do not favor a summary because of its position. If both summaries are similarly good "
        "or similarly flawed, return a tie. Ignore the reference summary if one appears inside "
        "a candidate; judge only the candidate summary text.\n\n"
        "Return only valid JSON with this exact schema:\n"
        '{"winner":"A"|"B"|"tie","faithfulness":"A"|"B"|"tie",'
        '"coverage":"A"|"B"|"tie","conciseness":"A"|"B"|"tie",'
        '"reason":"brief reason"}\n\n'
        f"Reddit post:\n{source}\n\n"
        f"Summary A:\n{response_a}\n\n"
        f"Summary B:\n{response_b}\n"
    )


def read_policy_scores(path: Path) -> dict[int, dict[str, dict[str, Any]]]:
    by_prompt: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            by_prompt[int(row["prompt_index"])][row["policy"]] = row
    return dict(by_prompt)


def load_existing(path: Path) -> tuple[set[tuple[int, str, str]], list[dict[str, Any]]]:
    if not path.exists():
        return set(), []
    rows = []
    seen = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(row)
            seen.add((int(row["prompt_index"]), row["policy_x"], row["policy_y"]))
    return seen, rows


def parse_pairs(values: list[str]) -> list[tuple[str, str]]:
    pairs = []
    for value in values:
        left, sep, right = value.partition(":")
        if not sep or not left or not right:
            raise ValueError(f"Invalid pair spec {value!r}; expected policy_a:policy_b")
        pairs.append((left, right))
    return pairs


def preference_from_winner(winner: str, left_is_a: bool, left: str, right: str) -> str:
    if winner not in {"A", "B", "tie"}:
        return "tie"
    if winner == "tie":
        return "tie"
    winner_is_left = (winner == "A" and left_is_a) or (winner == "B" and not left_is_a)
    return left if winner_is_left else right


def empty_summary_judgment(
    response_left: str,
    response_right: str,
    left_is_a: bool,
    left: str,
    right: str,
) -> dict[str, Any] | None:
    left_empty = not response_left.strip()
    right_empty = not response_right.strip()
    if not left_empty and not right_empty:
        return None
    if left_empty and right_empty:
        return {
            "winner": "tie",
            "preferred_policy": "tie",
            "faithfulness": "tie",
            "coverage": "tie",
            "conciseness": "tie",
            "reason": "both summaries are empty",
            "auto_judged": True,
        }

    preferred = right if left_empty else left
    preferred_is_a = (preferred == left and left_is_a) or (preferred == right and not left_is_a)
    winner = "A" if preferred_is_a else "B"
    empty_policy = left if left_empty else right
    return {
        "winner": winner,
        "preferred_policy": preferred,
        "faithfulness": winner,
        "coverage": winner,
        "conciseness": winner,
        "reason": f"{empty_policy} summary is empty",
        "auto_judged": True,
    }


def aggregate(rows: list[dict[str, Any]], pairs: list[tuple[str, str]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for left, right in pairs:
        pair_rows = [row for row in rows if row["policy_x"] == left and row["policy_y"] == right]
        left_wins = sum(row["preferred_policy"] == left for row in pair_rows)
        right_wins = sum(row["preferred_policy"] == right for row in pair_rows)
        ties = sum(row["preferred_policy"] == "tie" for row in pair_rows)
        auto_judged = sum(bool(row.get("auto_judged")) for row in pair_rows)
        non_ties = left_wins + right_wins
        metrics[f"{left}_vs_{right}"] = {
            "n": len(pair_rows),
            f"{left}_wins": left_wins,
            f"{right}_wins": right_wins,
            "ties": ties,
            "auto_judged": auto_judged,
            "api_judged": len(pair_rows) - auto_judged,
            f"{left}_win_rate_all": left_wins / len(pair_rows) if pair_rows else None,
            f"{left}_win_rate_ignoring_ties": left_wins / non_ties if non_ties else None,
        }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--policy-scores", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--num-prompts", type=int, default=None)
    parser.add_argument("--pairs", nargs="+", default=list(DEFAULT_PAIRS))
    parser.add_argument("--max-retries", type=int, default=None)
    parser.add_argument("--request-timeout", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    judge_cfg = config.get("pairwise_judge", {})
    set_seed(config["seed"])
    rng = random.Random(judge_cfg.get("seed", 123))

    model = args.model or judge_cfg.get("model", "gpt-5")
    max_retries = args.max_retries if args.max_retries is not None else judge_cfg.get("max_retries", 4)
    request_timeout = args.request_timeout if args.request_timeout is not None else judge_cfg.get("request_timeout", 120)
    num_prompts = args.num_prompts if args.num_prompts is not None else judge_cfg.get("num_prompts", 100)
    pairs = parse_pairs(args.pairs)

    output_dir = ensure_dir(args.output_dir or Path(judge_cfg.get("output_dir", "outputs/frontier_pairwise_judge")))
    comparisons_path = output_dir / "frontier_comparisons.jsonl"
    metrics_path = output_dir / "frontier_metrics.json"

    by_prompt = read_policy_scores(args.policy_scores)
    prompt_indices = sorted(by_prompt)[:num_prompts]
    seen, rows = load_existing(comparisons_path)

    with comparisons_path.open("a", encoding="utf-8") as handle:
        for prompt_index in prompt_indices:
            policies = by_prompt[prompt_index]
            for left, right in pairs:
                key = (prompt_index, left, right)
                if key in seen or left not in policies or right not in policies:
                    continue
                left_is_a = rng.random() < 0.5
                row_left = policies[left]
                row_right = policies[right]
                response_a = row_left["summary"] if left_is_a else row_right["summary"]
                response_b = row_right["summary"] if left_is_a else row_left["summary"]
                empty_judgment = empty_summary_judgment(
                    row_left["summary"],
                    row_right["summary"],
                    left_is_a,
                    left,
                    right,
                )
                if empty_judgment is None:
                    judgment = call_openai_judge(
                        judge_prompt(row_left["post"], response_a, response_b),
                        model,
                        request_timeout,
                        max_retries,
                    )
                    winner = judgment.get("winner", "tie")
                    judgment = {
                        "winner": winner if winner in {"A", "B", "tie"} else "tie",
                        "preferred_policy": preference_from_winner(winner, left_is_a, left, right),
                        "faithfulness": judgment.get("faithfulness", "tie"),
                        "coverage": judgment.get("coverage", "tie"),
                        "conciseness": judgment.get("conciseness", "tie"),
                        "reason": judgment.get("reason", ""),
                        "auto_judged": False,
                    }
                else:
                    judgment = empty_judgment
                result = {
                    "prompt_index": prompt_index,
                    "policy_x": left,
                    "policy_y": right,
                    "policy_x_position": "A" if left_is_a else "B",
                    **judgment,
                }
                handle.write(json.dumps(result) + "\n")
                handle.flush()
                rows.append(result)
                seen.add(key)

    metrics = {
        "judge_model": model,
        "policy_scores": str(args.policy_scores),
        "num_prompts_requested": num_prompts,
        "pairs": [f"{left}:{right}" for left, right in pairs],
        "pair_metrics": aggregate(rows, pairs),
    }
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
        handle.write("\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
