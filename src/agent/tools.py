"""
tools.py
--------
Tool implementations for the TeleConnect Retention Agent.
Each tool is a plain Python function that can be registered with any
LLM tool-calling framework (Anthropic, OpenAI, LangChain, etc.).

Adding a 6th tool: define a new function, add a JSON schema entry in
TOOL_SCHEMAS, and register it in the agent without touching orchestration.
"""

from __future__ import annotations
import json
import os
import random
import sqlite3
import uuid
from datetime import datetime
from typing import Any

import pandas as pd

from src.model.predict import predict_churn as _predict_churn

# ── Customer database ────────────────────────────────────────────────────────
# Resolves to project root/data/ regardless of working directory
_BASE = os.path.dirname(__file__)
_DATA_PATH = os.path.join(_BASE, "../../data/customers_clean.csv")
_customers: dict[str, dict] | None = None


def _load_customers() -> dict[str, dict]:
    global _customers
    if _customers is None:
        df = pd.read_csv(_DATA_PATH)
        # Normalise keys to lowercase for consistent lookup
        _customers = {
            str(row["customer_id"]).lower(): row.to_dict()
            for _, row in df.iterrows()
        }
    return _customers


# ── Persistent interaction log (SQLite) ─────────────────────────────────────
_DB_PATH = os.path.join(_BASE, "../../data/interactions.db")


def _get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(_DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS interactions (
            interaction_id TEXT PRIMARY KEY,
            customer_id    TEXT NOT NULL,
            agent_id       TEXT,
            outcome        TEXT,
            offer_presented TEXT,
            offer_accepted  INTEGER,
            notes          TEXT,
            logged_at      TEXT,
            schema_version TEXT
        )
    """)
    conn.commit()
    return conn


# ── Tool 1: predict_churn ────────────────────────────────────────────────────
def predict_churn(customer_features: dict) -> dict:
    """
    Run the trained GBM churn model on a customer's features.

    Args:
        customer_features: dict with customer attributes (see model/predict.py)

    Returns:
        {"churn_probability": float, "risk_tier": str, "top_risk_factors": list}
    """
    return _predict_churn(customer_features)


# ── Tool 2: lookup_customer ──────────────────────────────────────────────────
def lookup_customer(customer_id: str) -> dict:
    """
    Retrieve a customer profile by ID.

    Args:
        customer_id: TeleConnect customer ID (e.g. 'TC-004711')

    Returns:
        Full customer record or {"error": "not found"} if unknown.
    """
    db = _load_customers()
    cid = customer_id.strip().lower()
    record = db.get(cid)
    if record is None:
        for key in db:
            if cid in key or key in cid:
                record = db[key]
                break
    if record is not None:
        clean = {}
        for k, v in dict(record).items():
            try:
                if isinstance(v, float) and v == int(v):
                    clean[k] = int(v)
                else:
                    clean[k] = v
            except (ValueError, OverflowError):
                clean[k] = v
        return clean
    return {"error": f"Customer '{customer_id}' not found in database."}


# ── Tool 3: get_retention_offers ─────────────────────────────────────────────
_OFFER_CATALOG = {
    "high": {
        "month-to-month": [
            {"offer_id": "OFF-H1", "name": "Loyalty Lock-In", "description": "Switch to a 1-year contract and receive 20% off your monthly bill for 12 months.", "discount_pct": 20, "commitment_months": 12},
            {"offer_id": "OFF-H2", "name": "Premium Upgrade Bundle", "description": "Free upgrade to Fiber Optic internet + unlimited calling for 6 months.", "discount_pct": 0, "commitment_months": 6},
            {"offer_id": "OFF-H3", "name": "Retention Credit", "description": "$50 account credit applied immediately, no commitment required.", "discount_pct": 0, "commitment_months": 0},
        ],
        "one year": [
            {"offer_id": "OFF-H4", "name": "Renewal Bonus", "description": "Renew your annual contract and receive 3 months free at the end.", "discount_pct": 0, "commitment_months": 12},
        ],
        "two year": [
            {"offer_id": "OFF-H5", "name": "VIP Service Pack", "description": "Complimentary tech support tier upgrade and 15% discount on add-ons.", "discount_pct": 15, "commitment_months": 0},
        ],
    },
    "medium": {
        "month-to-month": [
            {"offer_id": "OFF-M1", "name": "Flex Saver", "description": "10% monthly discount for 6 months with no contract change required.", "discount_pct": 10, "commitment_months": 0},
            {"offer_id": "OFF-M2", "name": "Add-On Bundle", "description": "Free addition of one streaming service for 3 months.", "discount_pct": 0, "commitment_months": 0},
        ],
        "one year": [
            {"offer_id": "OFF-M3", "name": "Early Renewal Perk", "description": "Renew 3 months early and lock in your current rate for another 12 months.", "discount_pct": 0, "commitment_months": 12},
        ],
        "two year": [
            {"offer_id": "OFF-M4", "name": "Service Upgrade Offer", "description": "Complimentary speed upgrade for the remainder of your contract.", "discount_pct": 0, "commitment_months": 0},
        ],
    },
    "low": {
        "month-to-month": [
            {"offer_id": "OFF-L1", "name": "Appreciation Discount", "description": "5% loyalty discount for the next 3 months.", "discount_pct": 5, "commitment_months": 0},
        ],
        "one year": [],
        "two year": [],
    },
}


def get_retention_offers(risk_tier: str, contract_type: str) -> dict:
    """
    Return retention offers appropriate for a customer's risk tier and contract type.

    Args:
        risk_tier: "high", "medium", or "low"
        contract_type: "month-to-month", "one year", or "two year"

    Returns:
        {"offers": list[dict], "recommended_lead": str}
    """
    tier = risk_tier.lower().strip()
    contract = contract_type.lower().strip()

    tier_offers = _OFFER_CATALOG.get(tier, _OFFER_CATALOG["medium"])
    offers = tier_offers.get(contract, tier_offers.get("month-to-month", []))

    recommended = offers[0]["name"] if offers else "No specific offer; escalate to supervisor."

    return {
        "offers": offers,
        "recommended_lead": recommended,
        "count": len(offers),
    }


# ── Tool 4: log_interaction ───────────────────────────────────────────────────
def log_interaction(
    customer_id: str,
    outcome: str,
    offer_presented: str | None = None,
    offer_accepted: bool | None = None,
    notes: str | None = None,
    agent_id: str = "retention-bot-v1",
) -> dict:
    """
    Record the outcome of a retention conversation (persisted to SQLite).

    Args:
        customer_id: TeleConnect customer ID
        outcome: one of "offer_accepted", "offer_declined", "callback_scheduled",
                 "escalated", "no_action"
        offer_presented: name of the offer shown, if any
        offer_accepted: whether the customer accepted the offer
        notes: free-text notes from the conversation
        agent_id: ID of the agent/rep handling the call

    Returns:
        {"interaction_id": str, "logged_at": str, "status": "ok"}
    """
    VALID_OUTCOMES = {"offer_accepted", "offer_declined", "callback_scheduled",
                      "escalated", "no_action"}
    if outcome not in VALID_OUTCOMES:
        return {"error": f"Invalid outcome '{outcome}'. Must be one of {VALID_OUTCOMES}"}

    record = {
        "interaction_id": f"INT-{uuid.uuid4().hex[:8].upper()}",
        "customer_id": customer_id,
        "agent_id": agent_id,
        "outcome": outcome,
        "offer_presented": offer_presented,
        "offer_accepted": int(offer_accepted) if offer_accepted is not None else None,
        "notes": notes,
        "logged_at": datetime.utcnow().isoformat() + "Z",
        "schema_version": "1.0",
    }

    try:
        conn = _get_db()
        conn.execute(
            """INSERT INTO interactions VALUES
               (:interaction_id,:customer_id,:agent_id,:outcome,
                :offer_presented,:offer_accepted,:notes,:logged_at,:schema_version)""",
            record,
        )
        conn.commit()
        conn.close()
    except Exception as exc:
        return {"error": f"Failed to persist interaction: {exc}"}

    return {
        "interaction_id": record["interaction_id"],
        "logged_at": record["logged_at"],
        "status": "ok",
    }


# ── Tool 5: escalate_to_supervisor ───────────────────────────────────────────
def escalate_to_supervisor(
    customer_id: str,
    reason: str,
    context_summary: str,
    urgency: str = "normal",
) -> dict:
    """
    Transfer a case to a human supervisor with a context summary.
    Use when: legal threats, complex billing disputes, abuse, scenarios outside
    the agent's authority, or explicit customer request for a human.

    Args:
        customer_id: TeleConnect customer ID
        reason: short reason code — one of "legal_threat", "billing_dispute",
                "abuse", "complex_case", "customer_request", "other"
        context_summary: 1-3 sentence summary of the conversation so far
        urgency: "low", "normal", or "high"

    Returns:
        {"ticket_id": str, "assigned_to": str, "eta_minutes": int}
    """
    VALID_REASONS = {"legal_threat", "billing_dispute", "abuse",
                     "complex_case", "customer_request", "other"}
    VALID_URGENCY = {"low", "normal", "high"}

    reason = reason.lower().strip()
    urgency = urgency.lower().strip()

    if reason not in VALID_REASONS:
        reason = "other"
    if urgency not in VALID_URGENCY:
        urgency = "normal"

    eta = {"low": 30, "normal": 10, "high": 2}[urgency]
    supervisors = ["Sarah K.", "Marcus T.", "Divya R."]
    assigned = random.choice(supervisors)
    ticket_id = f"ESC-{uuid.uuid4().hex[:6].upper()}"

    log_interaction(
        customer_id=customer_id,
        outcome="escalated",
        notes=f"Escalation ticket {ticket_id} — {reason}. {context_summary}",
    )

    return {
        "ticket_id": ticket_id,
        "assigned_to": assigned,
        "eta_minutes": eta,
        "reason": reason,
        "urgency": urgency,
        "status": "supervisor_notified",
    }


# ── Tool registry and JSON schemas ───────────────────────────────────────────
TOOL_FUNCTIONS = {
    "predict_churn": predict_churn,
    "lookup_customer": lookup_customer,
    "get_retention_offers": get_retention_offers,
    "log_interaction": log_interaction,
    "escalate_to_supervisor": escalate_to_supervisor,
}

TOOL_SCHEMAS = [
    {
        "name": "predict_churn",
        "description": "Run the churn prediction model on a customer's features. Returns probability (0-1), risk tier (high/medium/low), and top 3 risk factors. Call AFTER lookup_customer to get the features.",
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_features": {
                    "type": "object",
                    "description": "Dictionary of customer attributes such as tenure_months, monthly_charges, satisfaction_score, contract_type, etc.",
                }
            },
            "required": ["customer_features"],
        },
    },
    {
        "name": "lookup_customer",
        "description": "Retrieve a customer's full profile by their TeleConnect ID (e.g. TC-004711). Always call this first when a customer ID is mentioned.",
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string", "description": "TeleConnect customer ID in format TC-XXXXXX"}
            },
            "required": ["customer_id"],
        },
    },
    {
        "name": "get_retention_offers",
        "description": "Get retention offers suitable for a customer's risk tier and contract type. Call AFTER predict_churn to know the risk tier.",
        "input_schema": {
            "type": "object",
            "properties": {
                "risk_tier": {"type": "string", "enum": ["high", "medium", "low"]},
                "contract_type": {"type": "string", "description": "Customer's contract type: 'month-to-month', 'one year', or 'two year'"},
            },
            "required": ["risk_tier", "contract_type"],
        },
    },
    {
        "name": "log_interaction",
        "description": "Record the outcome of a retention conversation. Call at the end of every interaction.",
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string"},
                "outcome": {
                    "type": "string",
                    "enum": ["offer_accepted", "offer_declined", "callback_scheduled", "escalated", "no_action"],
                },
                "offer_presented": {"type": "string"},
                "offer_accepted": {"type": "boolean"},
                "notes": {"type": "string"},
            },
            "required": ["customer_id", "outcome"],
        },
    },
    {
        "name": "escalate_to_supervisor",
        "description": "Transfer case to a human supervisor. Use for: legal threats, complex disputes, abuse, scenarios outside agent authority, or explicit customer request for a human.",
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string"},
                "reason": {
                    "type": "string",
                    "enum": ["legal_threat", "billing_dispute", "abuse", "complex_case", "customer_request", "other"],
                },
                "context_summary": {"type": "string", "description": "1-3 sentence summary of the conversation so far."},
                "urgency": {"type": "string", "enum": ["low", "normal", "high"]},
            },
            "required": ["customer_id", "reason", "context_summary"],
        },
    },
]
