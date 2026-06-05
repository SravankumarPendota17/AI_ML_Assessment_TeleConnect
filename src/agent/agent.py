"""
agent.py
--------
TeleConnect Retention Agent orchestration layer.

Uses the Anthropic Messages API with tool_use to chain tool calls.
The orchestration loop is generic: adding a 6th tool requires only
updating TOOL_SCHEMAS and TOOL_FUNCTIONS in tools.py — nothing here changes.
"""

from __future__ import annotations
import json
import os
import time
from typing import Any

import anthropic

from src.agent.tools import TOOL_SCHEMAS, TOOL_FUNCTIONS

SYSTEM_PROMPT = """You are the TeleConnect Retention Assistant, an AI agent that helps \
retention representatives handle at-risk customers in real time.

Your job is to:
1. Look up a customer's profile (always start here if a customer ID is given).
2. Run the churn prediction model to assess risk.
3. Retrieve appropriate retention offers based on risk tier and contract type.
4. Synthesize a clear, actionable recommendation for the representative — not a data dump.
5. Log the interaction outcome at the end.

Guidelines:
- If you receive a customer ID, call lookup_customer first before anything else.
- Always call predict_churn before recommending offers.
- If the customer mentions legal action, threats, or abuse, immediately escalate.
- If you receive an ambiguous request (e.g., no customer ID), ask one focused clarifying question.
- Your final response must be written for a human representative — plain language, specific actions.
- Never fabricate customer data. Use only what the tools return.
"""


class RetentionAgent:
    """Orchestrates multi-step tool calls for the retention workflow."""

    def __init__(self, api_key: str | None = None, max_iterations: int = 10):
        self.client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.max_iterations = max_iterations

    def run(self, user_message: str, conversation_history: list[dict] | None = None) -> dict:
        """
        Process a user message and return the agent's response.

        Args:
            user_message: Natural language message from the retention rep.
            conversation_history: Prior turns for multi-turn conversations.

        Returns:
            {
                "response": str,           # Final text for the rep
                "tool_calls": list[dict],  # Ordered list of tool calls made
                "iterations": int,
                "latency_ms": int,
            }
        """
        messages = list(conversation_history or [])
        messages.append({"role": "user", "content": user_message})

        tool_calls_made = []
        start = time.time()
        iterations = 0

        while iterations < self.max_iterations:
            iterations += 1

            response = self.client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                tools=TOOL_SCHEMAS,
                messages=messages,
            )

            # --- Append assistant message to history ---
            messages.append({"role": "assistant", "content": response.content})

            # --- Check stop reason ---
            if response.stop_reason == "end_turn":
                final_text = " ".join(
                    block.text for block in response.content if hasattr(block, "text")
                )
                return {
                    "response": final_text,
                    "tool_calls": tool_calls_made,
                    "iterations": iterations,
                    "latency_ms": int((time.time() - start) * 1000),
                }

            if response.stop_reason != "tool_use":
                final_text = " ".join(
                    block.text for block in response.content if hasattr(block, "text")
                )
                return {
                    "response": final_text or "(No response generated)",
                    "tool_calls": tool_calls_made,
                    "iterations": iterations,
                    "latency_ms": int((time.time() - start) * 1000),
                }

            # --- Execute tool calls ---
            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue

                tool_name = block.name
                tool_input = block.input
                tool_id = block.id

                tool_calls_made.append({
                    "tool": tool_name,
                    "input": tool_input,
                    "call_id": tool_id,
                })

                fn = TOOL_FUNCTIONS.get(tool_name)
                if fn is None:
                    result = {"error": f"Unknown tool '{tool_name}'"}
                else:
                    try:
                        result = fn(**tool_input)
                    except Exception as exc:
                        result = {"error": str(exc)}

                tool_calls_made[-1]["result"] = result

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "content": json.dumps(result),
                })

            messages.append({"role": "user", "content": tool_results})

        return {
            "response": "I was unable to complete the request within the allowed number of steps. Please try a more specific query or escalate manually.",
            "tool_calls": tool_calls_made,
            "iterations": iterations,
            "latency_ms": int((time.time() - start) * 1000),
        }
