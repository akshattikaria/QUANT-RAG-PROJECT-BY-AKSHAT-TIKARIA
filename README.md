# Quant-RAG

**Ask a question about a spreadsheet or a stock in plain English. Get a calculated
answer, along with the code and data behind it.**

AI chatbots can state a wrong number with full confidence. Here the AI doesn't do the sums
itself: it writes a short program, the program runs on the real data, and you can open it to
check. If the data can't answer the question, the app says so instead of guessing.

**[Try the live demo](https://akshattikaria.github.io/QUANT-RAG-PROJECT-BY-AKSHAT-TIKARIA/)**.
It runs in your browser, and the examples need no key or sign-up.

[![Watch the 1-minute demo video: ask a spreadsheet, then check the answer](docs/images/video.png)](https://akshattikaria.github.io/QUANT-RAG-PROJECT-BY-AKSHAT-TIKARIA/demo/quant-rag-demo.mp4)

![The app answering "What are my AAPL, MSFT and TSLA shares in holdings.csv worth in total?" with 16,112.14 USD](docs/images/answer.png)

| Question | Answer |
| --- | --- |
| "By how much did Marketing's total actual spend exceed its total budget?" | 3,550 (the file names no currency) |
| "Compare the risk factor of Microsoft and Tesla, which seems more risky?" | Tesla: its price swings are larger (48.5% a year against 35.3%) |
| "If I had put $1,000 into Microsoft stock on the first trading day of 2026, how much would it have been worth on December 18?" | $963.96, counting dividends |

*Results from test runs on 24 and 25 December 2026, with questions and answers shortened.*

<table>
  <tr>
    <td width="50%" rowspan="2" valign="top"><b>Open the code behind any answer</b><br><br><img src="docs/images/code.png" alt="Tesla's biggest one-day fall, 14.52%, with the Python program that calculated it"></td>
    <td width="50%" valign="top"><b>See how it read your spreadsheet</b><br><br><img src="docs/images/upload.png" alt="An uploaded file, showing that ₹1,20,000 was read as 120000 and 4% as 0.04"></td>
  </tr>
  <tr>
    <td valign="top"><b>It says no when the data can't answer</b><br><br><img src="docs/images/decline.png" alt="The app declining to give Apple's price at 11:30 AM because it only has daily prices"></td>
  </tr>
</table>

*Example files and real stock prices up to 18 December 2026.*

## How it works

```mermaid
flowchart LR
    Q[Your question] --> F[Find the right data]
    F --> W[AI writes a program]
    W --> S[Safety check]
    S -->|blocked| W
    S --> X[Run it in a sandbox]
    X -->|error| W
    X --> C[Check the result]
    C -->|problem found| W
    C --> A[Answer, code and source]
```

- **Messy files are fine.** It reads `₹1,20,000`, `(300)`, `12%`, many date styles and
  title rows, and shows how it read each column. If a column is unclear, it says why.
- **The AI doesn't get your table.** It is sent column names, types and date ranges.
  [What is sent](docs/security.md#what-the-ai-is-sent)
- **Results are checked before you see them.** Built-in rules catch mistakes such as a wrong
  start date, 0.24 shown as 0.24% instead of 24%, or a rise described as a fall.
- **Generated code is contained.** Only approved operations can run, by default in a Docker
  container with no network access.

## How accurate is it?

| Test | With a second AI reviewing | Without |
| --- | --- | --- |
| 15 unseen questions, first try | 13/15 | 14/15 |
| The same 15, after fixes | 14/15 | 15/15 |
| 50 project questions, first run | 34/50 | 41/49 |
| The same 50, after fixes | 50/50 | 50/50 |

The unseen questions came from a user and a separate AI model, and their accepted answers
were locked before the first run.

**The reviewing AI did not improve accuracy overall.** Across ten test runs it was ahead in
one, level in four and behind in five, and it nearly doubled the time and cost (from about
$0.002 to $0.004 a question at paid rates). It also approved the one wrong answer in the
final comparison. So it is now off by default, and simple built-in checks cover the mistakes
it missed in testing. With that setup, a rerun got all 65 right.

The "after fixes" scores and the rerun are from 25 December 2026, one run each. The fixes
were guided by these same questions, so the first tries are the fairer guide to new ones.
[How it is tested](evals/README.md)

## Run it yourself

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), Node.js 24, `make`
and Docker. No Docker? See [local testing without it](docs/setup.md#local-testing-without-docker).

```sh
git clone https://github.com/akshattikaria/QUANT-RAG-PROJECT-BY-AKSHAT-TIKARIA.git
cd QUANT-RAG-PROJECT-BY-AKSHAT-TIKARIA
make sync && make sandbox
cp .env.example .env
make run ARGS='ingest'   # Download a year of real stock prices
make run ARGS='index'
make run ARGS='demo'     # Full run with a scripted AI, so no key is needed
```

To ask your own questions in the web app, add a Google Gemini key and follow the
[web app setup](docs/setup.md#web-application).

## Limits

- Stock data covers Apple, Microsoft and Tesla: one year of daily prices, not live ones.
- Uploads are one CSV or Excel file at a time, up to 4 MiB, first sheet only.
- Everyone with the login shares one workspace. It is not built for public sign-ups.
- Answers can still be wrong, so check the code before relying on one.

## Built with

Python, FastAPI, LangChain, Gemini, FAISS, Pandas and Docker, with a Next.js, React and
Tailwind web app.

**More detail:** [setup](docs/setup.md) · [how it works](docs/how-it-works.md) ·
[security](docs/security.md) · [browser demo](demo/README.md) · [deployment](docs/deployment.md) · [accuracy tests](evals/README.md)

## License

[All rights reserved](LICENSE). You are welcome to read the code and try the demo. Please ask
before copying, reusing or selling any of it.
