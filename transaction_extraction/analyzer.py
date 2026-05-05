"""Normalize, validate, categorize, and audit extracted transactions."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


# Keyword -> category. First match wins. Easy to extend with more rules.
CATEGORY_RULES = [
    ("Housing",       ["rent", "mortgage", "lease"]),
    ("Utilities",     ["electric", "water bill", "gas bill", "internet", "comcast", "verizon", "at&t"]),
    ("Groceries",     ["whole foods", "trader joe", "safeway", "kroger", "grocery", "walmart", "costco"]),
    ("Dining",        ["restaurant", "cafe", "coffee", "starbucks", "mcdonald", "uber eats", "doordash", "grubhub"]),
    ("Travel",        ["uber", "lyft", "airline", "hotel", "airbnb", "delta", "united", "amtrak"]),
    ("Entertainment", ["netflix", "spotify", "hulu", "disney", "cinema", "movie"]),
    ("Subscriptions", ["subscription", "membership", "prime"]),
    ("Financial",     ["transfer", "fee", "interest", "atm", "withdrawal"]),
    ("Income",        ["payroll", "salary", "direct deposit"]),
]

FIXED_COST_CATEGORIES = {"Housing", "Utilities", "Subscriptions"}

SCHEMA_COLUMNS = {
    "date":        "Transaction Date",
    "description": "Description",
    "category":    "Transaction Category",
    "debit":       "Debit (-)",
    "credit":      "Credit (+)",
    "balance":     "Running Balance",
    "merchant":    "Merchant",
    "fixed_cost":  "Fixed Cost",
}


def normalize_merchant(description: str) -> str:
    """Strip common bank metadata and isolate the vendor name."""
    s = description.upper()
    s = re.sub(r"\b(PURCHASE AUTHORIZED ON|POS DEBIT|DEBIT CARD PURCHASE|RECURRING PAYMENT|ACH DEBIT|ACH CREDIT|CHECKCARD)\b", "", s)
    s = re.sub(r"\b\d{1,2}/\d{1,2}(/\d{2,4})?\b", "", s)         # dates
    s = re.sub(r"\b[A-Z0-9]{10,}\b", "", s)                       # long ref/card numbers
    s = re.sub(r"#\s*\d+", "", s)                                 # store numbers like #1234
    s = re.sub(r"[^A-Z0-9 &']+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.title() or description.strip()


def categorize(description: str, debit, credit) -> str:
    text = description.lower()
    for category, keywords in CATEGORY_RULES:
        if any(kw in text for kw in keywords):
            return category
    if credit and not debit:
        return "Income"
    return "Uncategorized"


def to_dataframe(extracted: dict) -> pd.DataFrame:
    """Convert OCR output to a DataFrame with internal lowercase columns."""
    df = pd.DataFrame(extracted.get("transactions", []))
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    for col in ("debit", "credit", "balance"):
        df[col] = pd.to_numeric(df.get(col), errors="coerce")
    if "merchant" not in df.columns or df["merchant"].isna().all():
        df["merchant"] = df["description"].apply(normalize_merchant)
    else:
        df["merchant"] = df["merchant"].fillna(df["description"].apply(normalize_merchant))

    if "category" not in df.columns or df["category"].isna().all():
        df["category"] = df.apply(
            lambda r: categorize(r["description"], r["debit"], r["credit"]), axis=1
        )
    else:
        fallback_mask = df["category"].isna() | (df["category"] == "")
        df.loc[fallback_mask, "category"] = df[fallback_mask].apply(
            lambda r: categorize(r["description"], r["debit"], r["credit"]), axis=1
        )
    df["fixed_cost"] = df["category"].isin(FIXED_COST_CATEGORIES)
    return df


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write the standardized schema CSV."""
    df.rename(columns=SCHEMA_COLUMNS).to_csv(path, index=False)


def validate_balances(df: pd.DataFrame, periods: list[dict]) -> list[dict]:
    """Validate each month independently against its own opening/closing balance.

    For every period, sum the transactions whose date falls in [start, end]
    and check that opening - debits + credits == closing.
    """
    results: list[dict] = []
    for p in periods:
        start = pd.to_datetime(p.get("start_date")).date()
        end = pd.to_datetime(p.get("end_date")).date()
        opening = p.get("opening_balance")
        closing = p.get("closing_balance")

        mask = df["date"].apply(lambda d: d is not None and start <= d <= end)
        period_df = df.loc[mask]
        debits = float(period_df["debit"].fillna(0).sum())
        credits = float(period_df["credit"].fillna(0).sum())
        computed = (opening or 0) - debits + credits
        matches = closing is not None and abs(computed - closing) < 0.01

        results.append({
            "period": f"{start} to {end}",
            "transactions_in_period": int(len(period_df)),
            "opening_balance": opening,
            "closing_balance_reported": closing,
            "closing_balance_computed": round(computed, 2),
            "total_debits": round(debits, 2),
            "total_credits": round(credits, 2),
            "matches": matches,
        })
    return results


def detect_anomalies(df: pd.DataFrame) -> list[dict]:
    """Flag duplicates, subscription spikes, and large one-off debits."""
    anomalies: list[dict] = []
    if df.empty:
        return anomalies

    # 1. Duplicate transactions within a 24-hour window (same description + amount).
    work = df.copy()

    # Check duplicates for debit
    for (description, debit), group in work.dropna(subset=["debit"]).groupby(["description", "debit"]):
        if len(group) < 2:
            continue
        dates = sorted(d for d in group["date"] if d is not None)
        for prev, curr in zip(dates, dates[1:]):
            if (curr - prev).days <= 1:
                anomalies.append({
                    "type": "duplicate_debit",
                    "description": description,
                    "amount": debit,
                    "dates": [str(prev), str(curr)],
                })

    # Check duplicates for credit
    for (description, credit), group in work.dropna(subset=["credit"]).groupby(["description", "credit"]):
        if len(group) < 2:
            continue
        dates = sorted(d for d in group["date"] if d is not None)
        for prev, curr in zip(dates, dates[1:]):
            if (curr - prev).days <= 1:
                anomalies.append({
                    "type": "duplicate_credit",
                    "description": description,
                    "amount": credit,
                    "dates": [str(prev), str(curr)],
                })

    debits = df.dropna(subset=["debit"])

    # 2. Subscription spikes: only check merchants categorized as Subscriptions.
    subscription_debits = debits[debits["category"].isin({"Subscriptions", "Entertainment"})]
    for merchant, group in subscription_debits.groupby("merchant"):
        if len(group) < 2:
            continue
        baseline = float(group["debit"].median())
        if baseline <= 0:
            continue
        for _, row in group.iterrows():
            if row["debit"] > baseline * 1.5:
                anomalies.append({
                    "type": "subscription_spike",
                    "merchant": merchant,
                    "amount": float(row["debit"]),
                    "baseline": round(baseline, 2),
                    "date": str(row["date"]),
                })

    # 3. Large one-off debits exceeding 20% of the average monthly spend.
    months = max(pd.to_datetime(debits["date"]).dt.to_period("M").nunique(), 1)
    avg_monthly_spend = float(debits["debit"].sum()) / months
    threshold = avg_monthly_spend * 0.2
    if threshold > 0:
        for _, row in debits.iterrows():
            if row["debit"] > threshold:
                anomalies.append({
                    "type": "large_one_off",
                    "merchant": row["merchant"],
                    "amount": float(row["debit"]),
                    "threshold": round(threshold, 2),
                    "date": str(row["date"]),
                })

    return anomalies
