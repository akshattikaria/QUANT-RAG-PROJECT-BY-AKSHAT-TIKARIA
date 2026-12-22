# Accuracy evaluation

Fifty questions with answers calculated separately from the agent. It measures how
often the live system is right, how fast it is, what it costs, and whether the AI
reviewer improves accuracy.

| Type | Questions | What it tests |
| --- | --- | --- |
| Stock prices | 15 | Averages, returns, volatility, drawdown, RSI, Sharpe ratio |
| Comparisons | 8 | Several stocks at once, correlation, beta, portfolios |
| Company fundamentals | 5 | Market value, margins, debt, P/E |
| Everyday wording | 5 | Company names and plain language instead of tickers |
| Uploaded files | 10 | Clean CSV files, including blanks and a file combined with prices |
| Should decline | 7 | Questions the data cannot answer |

```sh
make eval-check                 # No Gemini calls: answers, search, and cost estimate
make eval-live CONFIRM=yes      # Uses your Gemini quota; stops at $2 by default
make eval-report                # Accuracy table from the recorded runs
```

Pass options with `EVAL_ARGS`, for example `EVAL_ARGS="--name pilot --repeats 1"`.
Interrupted runs resume. Download data first with `make run ARGS='ingest'`.

## How grading works

- Answers are recalculated from the downloaded data, so a refresh does not break them.
- A number must match within 0.01%, or equal the right answer rounded to at least three
  significant digits. Rounding to a whole number does not count. Percentages count only when the result's unit says percent.
- "Wrong format" means the right number was present but not singled out as the answer.
- For "should decline" questions, any number is a failure and no number is a pass.
- Each question runs several times with and without the reviewer. Repeats are averaged
  per question before the confidence interval is calculated.
- Programs the reviewer rejects are run afterwards to see whether rejecting them was right.
- Service outages are reported separately and excluded from accuracy.

## Limits

The questions were written by this project, not by outside users, and cover three stocks
and three small, clean files. A decline is not checked for a good explanation, so a crash
on a "should decline" question also passes; the report counts declines with a stated reason. Results apply only to the model and date shown.
