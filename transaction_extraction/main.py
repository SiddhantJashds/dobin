"""Bank statement analysis pipeline.

Usage:
    python main.py samples/statement1.pdf samples/statement2.pdf

Outputs (under output/):
    <name>_transactions.csv  -- normalized schema
    <name>_report.json       -- balance validation + anomalies
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from analyzer import detect_anomalies, to_dataframe, validate_balances, write_csv
from ocr import GeminiOCR, OCRProvider


def analyze(file_path: str, ocr: OCRProvider, out_dir: Path) -> None:
    print(f"\n=== {file_path} ===")
    extracted = ocr.extract(file_path)

    df = to_dataframe(extracted)
    if df.empty:
        print("No transactions extracted.")
        return

    periods = extracted.get("periods", [])
    validation = validate_balances(df, periods)
    anomalies = detect_anomalies(df)

    stem = Path(file_path).stem
    csv_path = out_dir / f"{stem}_transactions.csv"
    report_path = out_dir / f"{stem}_report.json"

    write_csv(df, csv_path)
    report_path.write_text(json.dumps(
        {"validation": validation, "anomalies": anomalies},
        indent=2,
        default=str,
    ))

    matched = sum(1 for v in validation if v["matches"])
    print(f"  transactions: {len(df):>4}  ->  {csv_path}")
    print(f"  validation:   {matched}/{len(validation)} periods OK")
    print(f"  anomalies:    {len(anomalies):>4}  ->  {report_path}")


def build_ocr() -> OCRProvider:
    """Single place to swap OCR providers."""
    api_key = os.environ["GEMINI_API_KEY"]
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    return GeminiOCR(api_key=api_key, model=model)


def main(paths: list[str]) -> int:
    load_dotenv()
    if "GEMINI_API_KEY" not in os.environ:
        print("Set GEMINI_API_KEY in .env (see .env.example)")
        return 1

    ocr = build_ocr()
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)

    for p in paths:
        try:
            analyze(p, ocr, out_dir)
        except Exception as e:
            print(f"  failed: {e}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python main.py <statement.pdf> [more.pdf ...]")
        sys.exit(1)
    sys.exit(main(sys.argv[1:]))
