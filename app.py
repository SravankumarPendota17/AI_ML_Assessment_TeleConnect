"""
app.py
------
Streamlit demo for the TeleConnect Retention Agent.
Deploy to Streamlit Community Cloud, Hugging Face Spaces, or Railway.

Shows:
  - Chat interface for retention reps
  - Tool call trace (what was called, in order, with results)
  - Churn probability gauge
"""

import json
import os
import sys

import streamlit as st

# Allow imports from project root when running from /app directory
sys.path.insert(0, os.path.dirname(__file__))

from src.agent.agent import RetentionAgent

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TeleConnect Retention Agent",
    page_icon="📞",
    layout="wide",
)

st.title("📞 TeleConnect Retention Agent")
st.caption("AI-powered assistant for retention representatives | Part 2 Demo")

# ── Sidebar: agent config + quick sample queries ──────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Anthropic API Key", type="password",
                            value=os.environ.get("ANTHROPIC_API_KEY", ""),
                            help="Required. Set ANTHROPIC_API_KEY env var or paste here.")

    st.divider()
    st.header("🧪 Sample Queries")
    samples = [
        "I have customer TC-004711 on the line. They're considering leaving.",
        "Look up TC-000692 and tell me what offer to make.",
        "Customer TC-000066 just threatened to sue us over overbilling.",
        "I have a very upset high-risk customer but I don't have their ID yet.",
        "Can you update a customer's address?",
    ]
    for sample in samples:
        if st.button(sample, use_container_width=True):
            st.session_state["pending_input"] = sample

    st.divider()
    if st.button("🗑️ Clear conversation"):
        st.session_state["messages"] = []
        st.session_state["tool_history"] = []

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "tool_history" not in st.session_state:
    st.session_state["tool_history"] = []

# ── Main layout: chat left, tool trace right ──────────────────────────────────
col_chat, col_trace = st.columns([3, 2])

with col_chat:
    st.subheader("💬 Conversation")

    # Display history
    for msg in st.session_state["messages"]:
        role = msg["role"]
        with st.chat_message(role):
            st.markdown(msg["content"])

    # Input
    pending = st.session_state.pop("pending_input", None)
    user_input = st.chat_input("Type your message here...") or pending

    if user_input:
        if not api_key:
            st.error("Please enter your Anthropic API Key in the sidebar.")
            st.stop()

        # Show user message
        with st.chat_message("user"):
            st.markdown(user_input)
        st.session_state["messages"].append({"role": "user", "content": user_input})

        # Build conversation history for agent (exclude system messages)
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state["messages"][:-1]
        ]

        # Run agent
        with st.spinner("Agent is working..."):
            try:
                agent = RetentionAgent(api_key=api_key)
                result = agent.run(user_input, conversation_history=history)
            except Exception as e:
                result = {
                    "response": f"❌ Error: {e}",
                    "tool_calls": [],
                    "latency_ms": 0,
                    "iterations": 0,
                }

        # Show agent response
        with st.chat_message("assistant"):
            st.markdown(result["response"])
            st.caption(f"⏱️ {result['latency_ms']}ms · {result['iterations']} iterations · {len(result['tool_calls'])} tool calls")

        st.session_state["messages"].append({"role": "assistant", "content": result["response"]})

        # Store tool trace
        st.session_state["tool_history"].append({
            "user_input": user_input,
            "tool_calls": result["tool_calls"],
        })
        st.rerun()

with col_trace:
    st.subheader("🔧 Tool Call Trace")

    if not st.session_state["tool_history"]:
        st.info("Tool calls will appear here as the agent works.")
    else:
        for turn in reversed(st.session_state["tool_history"]):
            with st.expander(f"↩ \"{turn['user_input'][:60]}...\"" if len(turn['user_input']) > 60 else f"↩ \"{turn['user_input']}\"", expanded=True):
                if not turn["tool_calls"]:
                    st.write("_(no tools called)_")
                for i, call in enumerate(turn["tool_calls"], 1):
                    tool_color = {
                        "lookup_customer": "🔍",
                        "predict_churn": "🎯",
                        "get_retention_offers": "🎁",
                        "log_interaction": "📝",
                        "escalate_to_supervisor": "🚨",
                    }.get(call["tool"], "🔧")

                    st.markdown(f"**Step {i}: {tool_color} `{call['tool']}`**")

                    with st.container():
                        c1, c2 = st.columns(2)
                        with c1:
                            st.markdown("*Input:*")
                            st.json(call["input"], expanded=False)
                        with c2:
                            st.markdown("*Output:*")
                            result = call.get("result", {})

                            # Special display for churn prediction
                            if call["tool"] == "predict_churn" and "churn_probability" in result:
                                prob = result["churn_probability"]
                                tier = result.get("risk_tier", "")
                                color = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(tier, "⚪")
                                st.metric("Churn Probability", f"{prob:.1%}", delta=tier)
                                st.caption(f"{color} Risk tier: **{tier}**")
                                st.caption("Top factors: " + ", ".join(result.get("top_risk_factors", [])))
                            else:
                                st.json(result, expanded=False)

                    st.divider()
