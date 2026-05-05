"""OCR providers for bank statements.

To swap OCR backends, write a new subclass of OCRProvider and inject it in main.py.
The pipeline only depends on the abstract `extract()` contract, not on Gemini.
"""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from pathlib import Path

from google import genai


EXTRACTION_PROMPT = """You are extracting data from a bank statement.

A single statement may cover one OR multiple months. Each month has its own
opening and closing balance printed on the statement. Capture every period.

Return ONLY valid JSON (no commentary, no markdown fences) with this shape:
{
  "periods": [
    {
      "start_date": "YYYY-MM-DD",
      "end_date": "YYYY-MM-DD",
      "opening_balance": <number or null>,
      "closing_balance": <number or null>
    }
  ],
  "transactions": [
    {
      "date": "YYYY-MM-DD",
      "description": "<raw text exactly as printed>",
      "merchant": "<normalized vendor name>",
      "category": "<category>",
      "debit": <number or null>,
      "credit": <number or null>,
      "balance": <number or null>
    }
  ]
}

General rules:
- Convert dates to YYYY-MM-DD. Infer the year from the statement period if needed.
- Plain decimal numbers only: no currency symbols, no thousand separators.
- Keep description exactly as printed (do not strip metadata).
- Include every transaction row. Do not summarize, group, or skip.
- One period per month covered by the statement, with that month's printed
  opening and closing balance.

Debit vs. credit validation (CRITICAL — apply before writing each row):
Use the running balance column to confirm which column a transaction belongs in.
For each transaction, compare its balance to the balance of the row immediately
before it (or the period opening balance for the very first transaction):

  balance_change = current_balance - previous_balance

  - If balance_change is NEGATIVE  → money left the account → place the amount
    in "debit", set "credit" to null.
  - If balance_change is POSITIVE  → money entered the account → place the amount
    in "credit", set "debit" to null.
  - If balance_change is ZERO      → the transaction nets to zero; use the printed
    column header or description context to decide.
  - If no balance is printed for a row → fall back to the printed column position
    on the statement; do NOT guess.

The computed absolute amount must equal abs(balance_change). If it does not
match (e.g. the printed figure differs from what the balance change implies),
trust the balance column over the printed debit/credit column — the balance is
authoritative. Record the amount that reconciles with the balance change.

Never place the same non-zero amount in both debit and credit for a single row.

Merchant normalization rules (populate the "merchant" field):
- Strip bank-added metadata from description to isolate the core vendor name.
  Examples of metadata to remove: "PURCHASE AUTHORIZED ON 05/20",
  "POS DEBIT", "DEBIT CARD PURCHASE", "RECURRING PAYMENT", "ACH DEBIT",
  "ACH CREDIT", "CHECKCARD", transaction dates (e.g. "05/20"), long
  reference/card numbers (10+ digit sequences), and store numbers (e.g. "#1234").
- Title-case the result (e.g. "STARBUCKS STORE 1234" -> "Starbucks").
- If nothing meaningful remains, copy the raw description as-is.

Categorization rules (populate the "category" field — pick exactly one):
- "Housing"       : rent, mortgage, lease payments.
- "Utilities"     : electricity, water, gas, internet, phone bills (Comcast,
                    Verizon, AT&T, etc.).
- "Groceries"     : supermarkets and grocery stores (Whole Foods, Trader Joe's,
                    Safeway, Kroger, Walmart, Costco, etc.).
- "Dining"        : restaurants, cafes, coffee shops, food delivery
                    (Starbucks, McDonald's, Uber Eats, DoorDash, Grubhub, etc.).
- "Travel"        : rideshare, airlines, hotels, vacation rentals
                    (Uber, Lyft, Delta, United, Airbnb, Amtrak, etc.).
- "Entertainment" : streaming, cinema, gaming (Netflix, Spotify, Hulu,
                    Disney+, etc.).
- "Subscriptions" : recurring membership or subscription charges not covered
                    by Entertainment (Amazon Prime, etc.).
- "Financial"     : bank transfers, fees, interest charges, ATM withdrawals.
- "Income"        : payroll, salary, or direct deposit credits.
- "Uncategorized" : anything that does not fit the above.

Fixed-cost guidance: Housing, Utilities, and Subscriptions are considered fixed
recurring costs. Flag them consistently even if the amount varies slightly.
"""


class OCRProvider(ABC):
    """Abstract OCR provider. Returns a dict with opening_balance, closing_balance, transactions."""

    @abstractmethod
    def extract(self, file_path: str | Path) -> dict:
        ...


class GeminiOCR(OCRProvider):
    """Gemini implementation. Works for digital PDFs and scanned images alike."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash"):
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def extract(self, file_path: str | Path) -> dict:
        path = Path(file_path)
        uploaded = self.client.files.upload(file=path)
        response = self.client.models.generate_content(
            model=self.model,
            contents=[EXTRACTION_PROMPT, uploaded],
        )
        return _parse_json(response.text)


def _parse_json(text: str) -> dict:
    """Strip optional ```json fences and parse."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)
