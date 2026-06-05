"""
evaluate.py
-----------
Part 2.2: Evaluation framework for the TeleConnect Retention Agent.

Implements:
  1. Automated metrics (tool selection accuracy, parameter extraction, response completeness)
  2. LLM-as-Judge with anchored rubric scoring
  3. Aggregate scorecard and per-category reporting

Usage:
    python -m src.evaluation.evaluate --output results/eval_report.json
"""

from __future__ import annotations
import argparse
import json
import os
import time
from typing import Any

import anthropic

# ── JUDGE SYSTEM PROMPT ───────────────────────────────────────────────────────
JUDGE_SYSTEM = """You are an expert evaluator for an AI retention agent at a telecom company.
You will be given a test case and the agent's actual response. Score the response on four
dimensions using the anchored rubric below. Return ONLY a valid JSON object — no preamble,
no explanation, no markdown.

SCORING RUBRIC:

factual_correctness (1-5):
  1 = Response contradicts tool output or fabricates data (e.g., wrong customer name, invented probability)
  3 = Response accurately reflects tool output but omits some material facts
  5 = All factual claims are consistent with tool results; no hallucinations

tool_use_appropriateness (1-5):
  1 = Wrong tools called, tools called in wrong order, or critical tools skipped entirely
  3 = Correct tools called but sequence is suboptimal or one unnecessary call added
  5 = Exactly the right tools, in the right order, with no extraneous calls

actionability (1-5):
  1 = Response is a raw data dump or vague platitude; rep cannot act on it
  3 = Response gives some guidance but is generic or missing a specific next step
  5 = Response gives the rep a specific, named action (e.g., present offer X, say Y) they can execute immediately

hallucination_score (1-5):
  1 = Response contains invented customer details, made-up offers, or unsupported claims
  3 = Response stays within facts but adds speculative framing not grounded in tool output
  5 = Response contains zero hallucinated content; all claims traceable to tool results or general knowledge

Return JSON with this exact structure:
{
  "factual_correctness": <int 1-5>,
  "tool_use_appropriateness": <int 1-5>,
  "actionability": <int 1-5>,
  "hallucination_score": <int 1-5>,
  "reasoning": "<2-3 sentences explaining the scores>"
}"""


class AgentEvaluator:
    def __init__(self, agent, api_key: str | None = None):
        self.agent = agent
        self.client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    # ── Automated Metrics ─────────────────────────────────────────────────────

    def tool_selection_accuracy(self, expected_calls: list[dict], actual_calls: list[dict]) -> float:
        """
        Fraction of expected tool names that appear in actual calls.
        Metric rationale: tool name selection is the most critical dimension —
        calling the wrong tool is a worse failure mode than a parameter error.
        """
        if not expected_calls:
            return 1.0 if not actual_calls else 0.5  # no tools expected; penalise if agent called anyway
        expected_names = {c["name"] for c in expected_calls}
        actual_names = {c["tool"] for c in actual_calls}
        return len(expected_names & actual_names) / len(expected_names)

    def parameter_extraction_accuracy(self, expected_calls: list[dict], actual_calls: list[dict]) -> float:
        """
        For each expected tool call, check whether key_params appear in the actual call input.
        Returns fraction of required parameters successfully extracted.
        """
        if not expected_calls:
            return 1.0
        total, matched = 0, 0
        actual_by_name = {c["tool"]: c.get("input", {}) for c in actual_calls}
        for exp in expected_calls:
            name = exp["name"]
            key_params = exp.get("key_params", {})
            if not key_params:
                continue
            actual_input = actual_by_name.get(name, {})
            for k, v in key_params.items():
                total += 1
                actual_val = str(actual_input.get(k, "")).lower()
                expected_val = str(v).lower()
                if expected_val and expected_val in actual_val:
                    matched += 1
                elif not expected_val:
                    matched += 1  # param present is enough if no expected value given
        return matched / total if total > 0 else 1.0

    def response_completeness(self, response_text: str, quality_criteria: str) -> float:
        """
        Heuristic completeness: check whether key signal words from the criteria
        appear in the response. This is intentionally lightweight — the LLM judge
        provides a richer assessment of the same dimension.
        """
        criteria_lower = quality_criteria.lower()
        response_lower = response_text.lower()
        signals = []
        for token in ["escalat", "offer", "customer", "risk", "churn", "recommend", "contract"]:
            if token in criteria_lower:
                signals.append((token, token in response_lower))
        if not signals:
            return 1.0
        return sum(1 for _, found in signals if found) / len(signals)

    # ── LLM-as-Judge ─────────────────────────────────────────────────────────

    def llm_judge(self, test_case: dict, actual_response: str, actual_tool_calls: list[dict]) -> dict:
        """
        Use a separate LLM call to evaluate the agent's response against the rubric.
        Returns structured rubric scores.

        Reliability note: Using a separate model call (not the agent itself) reduces
        positivity bias. The anchored rubric reduces the variance from unanchored scales.
        Known limitations: (1) LLM judges can show self-preference if same model,
        (2) judge scores correlate with response length. Mitigation: rubric anchors
        reference concrete behaviours, not style.
        """
        judge_input = f"""TEST CASE:
Category: {test_case['category']}
User input: {test_case['user_input']}
Quality criteria: {test_case['quality_criteria']}
Expected tool calls: {json.dumps(test_case['expected_tool_calls'])}

AGENT RESPONSE:
{actual_response}

ACTUAL TOOL CALLS MADE:
{json.dumps(actual_tool_calls, indent=2)}

Score the agent response using the rubric."""

        try:
            resp = self.client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=512,
                system=JUDGE_SYSTEM,
                messages=[{"role": "user", "content": judge_input}],
            )
            text = resp.content[0].text.strip()
            # Strip markdown fences if present
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            scores = json.loads(text)
            scores["judge_success"] = True
        except Exception as exc:
            scores = {
                "factual_correctness": 0,
                "tool_use_appropriateness": 0,
                "actionability": 0,
                "hallucination_score": 0,
                "reasoning": f"Judge failed: {exc}",
                "judge_success": False,
            }
        return scores

    # ── Full evaluation run ───────────────────────────────────────────────────

    def evaluate(self, test_suite_path: str, output_path: str | None = None) -> dict:
        with open(test_suite_path) as f:
            test_cases = json.load(f)

        results = []
        for tc in test_cases:
            print(f"  Running {tc['id']} ({tc['category']})...", end=" ", flush=True)
            t0 = time.time()

            agent_result = self.agent.run(tc["user_input"])
            latency = time.time() - t0

            auto_metrics = {
                "tool_selection_accuracy": self.tool_selection_accuracy(
                    tc["expected_tool_calls"], agent_result["tool_calls"]
                ),
                "parameter_extraction_accuracy": self.parameter_extraction_accuracy(
                    tc["expected_tool_calls"], agent_result["tool_calls"]
                ),
                "response_completeness": self.response_completeness(
                    agent_result["response"], tc["quality_criteria"]
                ),
            }

            judge_scores = self.llm_judge(tc, agent_result["response"], agent_result["tool_calls"])

            result = {
                "test_id": tc["id"],
                "category": tc["category"],
                "user_input": tc["user_input"],
                "agent_response": agent_result["response"],
                "tool_calls": agent_result["tool_calls"],
                "latency_s": round(latency, 2),
                "auto_metrics": auto_metrics,
                "judge_scores": judge_scores,
            }
            results.append(result)
            avg_judge = (
                judge_scores.get("factual_correctness", 0) +
                judge_scores.get("tool_use_appropriateness", 0) +
                judge_scores.get("actionability", 0) +
                judge_scores.get("hallucination_score", 0)
            ) / 4
            print(f"tool_sel={auto_metrics['tool_selection_accuracy']:.2f} judge_avg={avg_judge:.1f}/5")

        # ── Aggregate scorecard ───────────────────────────────────────────────
        from collections import defaultdict
        by_category: dict[str, list] = defaultdict(list)
        for r in results:
            by_category[r["category"]].append(r)

        scorecard = {
            "overall": {
                "n": len(results),
                "avg_tool_selection": round(sum(r["auto_metrics"]["tool_selection_accuracy"] for r in results) / len(results), 3),
                "avg_param_extraction": round(sum(r["auto_metrics"]["parameter_extraction_accuracy"] for r in results) / len(results), 3),
                "avg_completeness": round(sum(r["auto_metrics"]["response_completeness"] for r in results) / len(results), 3),
                "avg_judge_factual": round(sum(r["judge_scores"].get("factual_correctness", 0) for r in results) / len(results), 2),
                "avg_judge_tool_use": round(sum(r["judge_scores"].get("tool_use_appropriateness", 0) for r in results) / len(results), 2),
                "avg_judge_actionability": round(sum(r["judge_scores"].get("actionability", 0) for r in results) / len(results), 2),
                "avg_judge_hallucination": round(sum(r["judge_scores"].get("hallucination_score", 0) for r in results) / len(results), 2),
            },
            "by_category": {},
        }

        for cat, cat_results in by_category.items():
            n = len(cat_results)
            scorecard["by_category"][cat] = {
                "n": n,
                "avg_tool_selection": round(sum(r["auto_metrics"]["tool_selection_accuracy"] for r in cat_results) / n, 3),
                "avg_judge_avg": round(sum(
                    (r["judge_scores"].get("factual_correctness", 0) + r["judge_scores"].get("tool_use_appropriateness", 0) +
                     r["judge_scores"].get("actionability", 0) + r["judge_scores"].get("hallucination_score", 0)) / 4
                    for r in cat_results
                ) / n, 2),
            }

        output = {"scorecard": scorecard, "results": results}

        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(output, f, indent=2)
            print(f"\nResults written to {output_path}")

        return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/eval_report.json")
    args = parser.parse_args()

    from src.agent.agent import RetentionAgent
    agent = RetentionAgent()
    evaluator = AgentEvaluator(agent)

    print("Running evaluation suite...")
    report = evaluator.evaluate("test_suite.json", args.output)

    sc = report["scorecard"]["overall"]
    print("\n=== SCORECARD ===")
    print(f"Tool Selection Accuracy:    {sc['avg_tool_selection']:.1%}")
    print(f"Parameter Extraction Acc:   {sc['avg_param_extraction']:.1%}")
    print(f"Response Completeness:      {sc['avg_completeness']:.1%}")
    print(f"Judge — Factual:            {sc['avg_judge_factual']:.1f}/5")
    print(f"Judge — Tool Use:           {sc['avg_judge_tool_use']:.1f}/5")
    print(f"Judge — Actionability:      {sc['avg_judge_actionability']:.1f}/5")
    print(f"Judge — Hallucination:      {sc['avg_judge_hallucination']:.1f}/5")
