# Browser demo

**[Open the demo](https://akshattikaria.github.io/QUANT-RAG-PROJECT-BY-AKSHAT-TIKARIA/)**

A public version of Quant-RAG that needs no server. The project's own Python runs inside the
visitor's browser using [Pyodide](https://pyodide.org/).

- **Examples need no key.** Each shows a saved answer from a real Gemini run. "Run the program
  now" runs its program again in the browser and compares the result.
- **Visitors can ask their own questions with their own Gemini key.** The key goes from their
  browser straight to Google and is never saved.

## Same code, different surroundings

The demo uses unmodified copies of `agent.py`, `retriever.py`, `code_policy.py` and the other
files it needs. [`browser_agent.py`](browser_agent.py) stands in for the parts that can't run in
a browser: LangChain, FAISS and Docker. A test checks that Gemini is sent exactly the same text
as in the full app.

As a further check on 25 December 2026, 580 different programs that Gemini had written during
the accuracy tests were run in the browser version of Python. All 580 gave the saved result.

File uploads are left out, and the optional AI reviewer is off.

## Data

| File | Source |
| --- | --- |
| `exchange-rates.csv` | [European Central Bank](https://data.ecb.europa.eu/) daily reference rates, 18 December 2025 to 18 December 2026, rearranged into one table |
| `coffee-shop-sales.csv` | Invented for this demo |

The stock prices used by the full app are not published here, because
[Yahoo's data is meant for personal use](https://github.com/ranaroussi/yfinance).

## Build it

```sh
make demo                                  # Creates frontend/out, ready for any static host
python3 -m http.server -d frontend/out     # Open http://localhost:8000
```

After changing the data or the example questions:

```sh
uv run python -m demo.prepare data
uv run python -m demo.prepare examples     # Uses about 5 to 8 Gemini calls
```

The "Publish demo" workflow puts it on GitHub Pages. It only runs when started by hand.
