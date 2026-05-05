# Transaction Extraction

A pipeline that extracts, normalizes, validates, and audits bank statement transactions using Google Gemini as the OCR/extraction backend.

## How It Works

```
PDF / image  →  Gemini OCR  →  normalize & categorize  →  validate balances  →  detect anomalies  →  CSV + JSON report
```

### 1. Extraction with Gemini

All OCR and data extraction is handled by **Google Gemini** (`gemini-2.5-flash` by default). The PDF or image is uploaded directly to the Gemini Files API, and the model is prompted to return structured JSON containing:

- **periods** — one entry per statement month, each with `start_date`, `end_date`, `opening_balance`, and `closing_balance`
- **transactions** — every row as-printed, with `date`, `description`, `merchant`, `category`, `debit`, `credit`, and `balance`

The extraction prompt instructs Gemini to handle three things in a single pass:

**Debit / credit validation** — before writing each row the model computes `balance_change = current_balance − previous_balance` (using the period opening balance for the first row). A negative change means debit; a positive change means credit. The running balance is treated as authoritative: if the printed debit/credit figure conflicts with the balance change, the model records the amount that reconciles with the balance.

**Merchant normalization** — bank metadata is stripped from the raw description (`PURCHASE AUTHORIZED ON MM/DD`, `POS DEBIT`, `ACH DEBIT/CREDIT`, `CHECKCARD`, long reference numbers, store numbers) and the result is title-cased to produce a clean vendor name.

**Category assignment** — the model assigns one of the predefined categories (see table below) based on the normalized merchant and description context.

The OCR layer (`ocr.py`) is abstracted behind an `OCRProvider` interface, so the Gemini backend can be swapped for another provider without touching the rest of the pipeline.

### 2. Normalization & Categorization

After extraction, `analyzer.py → to_dataframe` uses the `merchant` and `category` fields returned by the LLM directly. If either field is missing or blank for a row, it falls back to local logic:

- **Merchant fallback** — regex-based stripping of bank metadata tokens.
- **Category fallback** — keyword-match ruleset (first match wins).

| Category | Type | Examples |
|---|---|---|
| Housing | Fixed cost | rent, mortgage, lease |
| Utilities | Fixed cost | electric, internet, Comcast, Verizon |
| Subscriptions | Fixed cost | subscription, membership, Prime |
| Groceries | Discretionary | Whole Foods, Walmart, Costco |
| Dining | Discretionary | restaurants, Starbucks, DoorDash |
| Travel | Discretionary | Uber, Lyft, airline, hotel, Airbnb |
| Entertainment | Discretionary | Netflix, Spotify, Hulu, Disney+ |
| Financial | Financial | transfer, fee, interest, ATM withdrawal |
| Income | Income | payroll, salary, direct deposit |
| Uncategorized | — | anything else |

- `fixed_cost` is flagged `True` for Housing, Utilities, and Subscriptions.

### 3. Balance Validation

`validate_balances` checks each statement period independently:

```
computed_closing = opening_balance − total_debits + total_credits
```

A period **passes** if `|computed_closing − reported_closing| < $0.01`. Results include transaction count, both closing figures, and a `matches` boolean for every period.

### 4. Anomaly Detection

`detect_anomalies` flags three categories of suspicious activity:

| Anomaly type | Detection rule |
|---|---|
| `duplicate_debit` / `duplicate_credit` | Same description + same amount appears ≥ 2 times within a 24-hour window |
| `subscription_spike` | A **Subscriptions or Entertainment** merchant's charge exceeds **1.5×** that merchant's median debit |
| `large_one_off` | A single debit exceeds **20%** of the average monthly spend across the statement |

## Output Files

For each input file, the pipeline writes to `output/`:

| File | Contents |
|---|---|
| `<name>_transactions.csv` | Normalized transactions with human-readable column names |
| `<name>_report.json` | Balance validation results and anomaly list |

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```
GEMINI_API_KEY=your_key_here
# Optional — defaults to gemini-2.5-flash
GEMINI_MODEL=gemini-2.5-flash
```

## Usage

```bash
python main.py samples/statement1.pdf samples/statement2.pdf
```

You can pass any number of PDFs or images. Each is processed independently.
