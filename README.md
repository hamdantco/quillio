# 📚 Quillio

> Formerly called Digital Product Factory. The brand name lives in one place,
> `BRAND_NAME` near the top of `app.py`.

A small desktop app that writes complete e-books for you using an AI model. You
describe (or let it pick) a topic, it plans the book, writes every chapter, checks
the writing for problems, and then saves a finished PDF that you can download.

It uses the **Groq API** (the cloud service at [console.groq.com](https://console.groq.com/keys))
through Groq's official Python SDK, with the API key kept in a local `.env` file.
**Ollama** (a model running on your own computer) and any **custom AI API** that
speaks the OpenAI chat format (OpenAI, OpenRouter, Together, Mistral, LM Studio,
llama.cpp and similar) can still be selected in Settings as alternatives.

---

## 1. The 30-second version

1. Open the app in your browser.
2. Choose **Automatic** (the app picks a proven, practical product idea you have
   not published yet) or **Manual** (you type the topic, audience and any
   requirements, and the AI follows them).
3. Pick how many chapters you want and click **Create e-book**.
4. Wait while it plans, writes, builds the practical toolkit and quality-checks
   the book. Problems found by the automatic checks are repaired and the book is
   checked again before you see it.
5. Read the **Quality Control Report**, the chapter preview and the toolkit
   preview.
6. Tick the approval box and click **Approve and Export PDF**.
7. Download the PDF, or find it later in the **Product Library** page.

---

## 2. What you need before you start

### Option A — Groq cloud API (the default)

| Requirement | Why |
|---|---|
| Windows computer | The project was set up on Windows |
| A **Groq API key** (free tier available at [console.groq.com/keys](https://console.groq.com/keys)) | Authenticates every request to Groq |
| Internet connection | Groq runs the model in the cloud |
| Python 3.13 (the project already includes a `.venv` folder) | Needed to run the app |

The key goes in a file called **`.env`** in this folder, on one line:

```
GROQ_API_KEY=your_groq_api_key_here
```

Copy `.env.example` to `.env` and paste your key after `GROQ_API_KEY=` (or use
`Copy-Item .env.example .env` in PowerShell and edit the copy). **Never** put the
key in `app.py` or `config.json`. `.env` is listed in `.gitignore`, so git will
never commit it. If you change the key while the app is running, just save the file
and press **Test connection** — no restart needed.

The model is chosen in **Settings** from a live list of the models your Groq account
can use; the default is `openai/gpt-oss-120b`.

### Option B — Local AI with Ollama (free, optional)

Install [Ollama](https://ollama.com), pull a model (`ollama pull qwen3:4b-instruct`)
and keep the Ollama app running. Then select **Ollama (local)** in Settings. If it is
closed, the app shows *"Cannot connect to Ollama."*

### Option C — A custom AI API (optional)

Any service that speaks the OpenAI chat format works (OpenAI, OpenRouter, Together,
Mistral, LM Studio, llama.cpp). You need its **base URL**, **model name** and usually
an **API key**; enter them in Settings. A key typed there is saved in plain text in
`config.json`, so prefer the `.env` route for Groq.

> **Note:** a cloud API usually charges per request, and generating a 3–6 chapter
> book makes many requests. Groq's free tier has rate limits (see Troubleshooting).


---

## 3. How to start the app

From this folder (`DigitalProductFactory`), run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

A browser window should open automatically at `http://localhost:8501`. If it does
not, open that address yourself.

To stop the app, return to the terminal and press `Ctrl + C`.

> **Tip:** The **Settings** page has a **Test connection** button. Press it
> first if anything seems broken — it tells you straight away whether the key is
> loaded from `.env` and whether the selected Groq model answers.

---

## 4. What the files in this folder are

| File / folder | What it is |
|---|---|
| `app.py` | **The application**: planning, writing, repair, review, export and the three pages. |
| `quality_checks.py` | Deterministic checks: plan vs finished chapter, exercises, promised toolkit/resources, generic advice, weak examples, unsupported generalisations, repeated structures. |
| `quality_scoring.py` | The six scores, overall score, factual-error caps, critical error list and readability check. |
| `quality_verifier.py` | Source-backed fact verification: web search, public page/PDF fetch, claim-vs-source adjudication and exact-quote validation. |
| `.env` | **Your secret Groq API key** (`GROQ_API_KEY=...`). Private, never committed, never shown in the app. |
| `.env.example` | A safe template for `.env` with a placeholder instead of a key. |
| `.gitignore` | Tells git to ignore `.env` and other local files so the key cannot be committed. |
| `config.json` | Created the first time you press **Save settings**. Holds the provider choice and model. It no longer stores the Groq key. You can delete it to reset to defaults. |
| `app_backup.py` | An identical copy of `app.py`, kept as a safety backup. |
| `app_before_custom_api.py` | The version before the custom API option was added (Ollama only). |
| `app_before_quality_fix.py` | An older version from before the quality checker was improved. |
| `app_before_thinking_fix.py` | An older version from before the "thinking text" cleanup was added. |
| `products/` | Every finished e-book PDF is saved here. |
| `.venv/` | The Python environment with all the required libraries already installed. |
| `.vscode/` | Settings for the VS Code editor (used for debugging). |

You only ever need to edit `app.py`. The other `app_before_*.py` files are history —
you can ignore them, or delete them if you want a tidier folder.


---

## 5. How it works, step by step

The app is a pipeline. Each stage passes its result to the next. The AI stages
all go through one function, `ask_ai`, which sends the request to whichever
provider you chose in Settings (Groq by default, or Ollama / a custom API).

The whole run is coordinated by one function, `produce_product` (see section 5b).

### Step 1 — Planning the book (`create_product_brief`)

In **Automatic** mode there is an optional **Topic or interest** box:

- If you type a topic (for example "Saving money on groceries"), the AI plans a
  fresh, specific e-book around that request: it chooses the audience, title and
  chapters itself.
- If you leave it empty, the app picks a fresh idea for you from its curated list
  (`AUTOMATIC_IDEAS`, near the top of `app.py`). The pick is **random** among the
  ideas not already tried in this browser session and not already published in the
  product folder, so a new visitor never defaults to the first idea in the list
  (which is why Automatic used to keep producing the CV/cover-letter/interview
  book). After a creation attempt that idea is remembered for the session, so the
  next Automatic run rotates to a different one; once the whole list has been
  tried, the rotation starts over. The preview card shows the picked idea and the
  book that gets written is the same one.

In **Manual** mode the topic, audience and requirements are exactly what you typed.

The AI then plans the book as structured data: title, subtitle, topic, audience,
the reader's problem and promise, the chapter list, and for **every** chapter an
objective, key points, an example, practical steps, an exercise and a takeaway.
The plan is validated strictly and re-requested up to three times if it breaks a
rule (wrong chapter count, placeholder text, mismatched titles).

### Step 2 — Writing each chapter (`generate_chapter`)

Non-fiction chapters are written as one complete short chapter of **250–300 words**
(about one PDF page), with a short introduction, three or four practical points,
one clearly labelled fictional example and a closing "Chapter takeaway" line.
Children's books keep their own longer story format. If a reply is cut off, the app
asks the model to continue until it actually finishes. The finished text is cleaned
(no repeated headings, no word-count lines, no leaked AI thinking text) and
validated for length.

### Step 3 — Practical toolkit (`generate_toolkit`)

Every non-children book gets a **Toolkit appendix**, generated after the chapters
and checked separately. Job-application books (CV, cover letter, interviews) get a
fictional sample CV, a sample cover letter, fill-in templates, 12 interview practice
questions and a final checklist. Other books get a quick-start checklist, fill-in
templates and worksheets, fictional worked examples, practice questions and key
terms. The toolkit is retried until every required section, question count and
checklist count is present. Generated web or email addresses are stripped; only
the verified resource list holds links.

### Step 4 — Quality control (`review_product`)

The draft is checked automatically in two ways.

**Rule-based checks** (no AI involved — fast and reliable):

- **Arithmetic** — finds sums like `12 + 8 = 25` and works out the correct answer.
- **Country relevance** — in Pakistan-focused books, flags services such as
  *Paytm* or *Zomato* that may not actually operate there, so you can verify them.
- **Missing resources** — flags phrases like "download the template" because the
  factory never created such a file.
- **Figures and examples** — flags percentages outside a clearly labelled
  "Example (fictional)", half-finished STAR examples, and unlabelled worked examples.
  STAR parts are recognised in the forms models actually write — `(Situation)`,
  `*Situation*:`, `**Situation:**`, `Situation -` — and any STAR-style example
  without both Action and Result is flagged as `incomplete_example`.
- **Writing glitches** — meta/assignment language, non-English script, unclosed
  bold markers, repeated headings, repeated sentences or phrases.
- **Toolkit checks** — required sections, word range, question and checklist counts.
- **Structure** — checks each chapter has an example, a practice exercise, practical
  steps and a takeaway, does not end mid-sentence, and that code blocks are closed.
- **Plan coverage (new)** — compares every finished chapter with its original
  `chapter_plans`: promised key points, an example matching the plan, and a real
  practice exercise the reader can carry out using the chapter's steps. An exercise
  is flagged when it is missing, vague, or off-topic: the topic-overlap test ignores
  basic function words ("the", "and", "how", "for"…) and generic instruction verbs
  ("write", "list", "describe"…), so an unrelated task such as writing a poem cannot
  pass as a budgeting exercise.
- **Promised deliverables (new)** — checks the toolkit and chapters really include
  the checklist, templates, worksheets, examples, glossary or practice questions
  the brief or your requirements promised, and that a promised resource list exists.
- **Content depth (new)** — flags empty encouragement ("be confident", "work hard"),
  chapters without concrete actionable steps, labelled examples too thin to show a
  real situation, and broad unsupported claims ("most portals…", "every authority
  always…", "studies show…").
- **Repetition (new)** — flags chapters that open the same way, reuse the same
  distinctive opening phrase in three or more chapters, or repeat the same
  explanation.
- **Readability (new)** — estimates Flesch reading ease per chapter and flags
  unusually dense text for a practical guide.

**Source-backed fact verification** (`quality_verifier.py`, new) — this is separate
from the AI editor and never treats an AI opinion as proof:

1. An AI pass (with a rule-based fallback) extracts up to 4 externally checkable
   claims per chapter (16 per book): rules, fees, dates, eligibility, exam formats,
   statistics and what an official body publishes or requires. Advice and
   clearly-labelled fictional examples are skipped.
2. Each claim is searched on the public web (DuckDuckGo HTML, then DuckDuckGo
   Lite). Only **official** sources (`.gov`, `.mil`, `.edu`, `.ac` and major
   international bodies) and **reference** sources (Wikipedia, Britannica, major
   news outlets) are accepted; blogs and exam-prep sites are ignored. If no trusted
   result appears, the checker retries with an official-domain search and then the
   Wikipedia search API. Candidate pages and PDFs are downloaded and their visible
   text extracted (`pypdf` reads PDFs).
3. A second AI call compares each claim **only** with the fetched excerpts (never
   its own knowledge) and must return `verified`, `contradicted` or `unsupported`
   plus the ID of a source retrieved for that claim and an exact quotation.
4. The quote is checked against the downloaded source text (footnote markers like
   `[c]` ignored). If it is not there, the claim is downgraded to `unsupported`.
   So `verified`/`contradicted` always means: a fetched reliable source contains
   the quoted evidence. Blog snippets are never accepted as proof.
5. A deterministic **country guard** also runs (new). When the book has a set
   country and the cited source never mentions that country but clearly centres
   on another one (named repeatedly, or in the page title), a `verified` or
   `contradicted` verdict is downgraded to `unsupported` with the reason "The
   source is about X, not Y". This keeps the country rule working even when a
   smaller model ignores the instruction in the prompt.

Results are cached by chapter text, so a repair round only re-checks chapters that
actually changed. If no engine can search (for example a bot challenge or no
network), the report says so as `fact_check_unavailable` instead of pretending the
claims were unsupported.

**AI review** — a second AI pass reads every chapter as a strict editor and reports
problems such as unsupported claims, repetition or vague advice, and checks the
chapter against your requirements. If this review **fails**, the app records a
HIGH-severity warning saying the chapter was not reviewed — it never silently
pretends a failed check was a pass.

Every issue is labelled **HIGH**, **MEDIUM** or **LOW** and shows the problem text,
the reason, and a suggested fix. Fact-check issues also carry the checked source
URL, its title and the evidence quotation.

**Six separate scores** (`quality_scoring.py`, new). The report shows Accuracy,
Practical usefulness, Content depth, Originality and repetition, Completeness and
Readability, each out of 100, plus a weighted overall score (weights: Accuracy 30%,
Practical usefulness 20%, Content depth 15%, Originality 10%, Completeness 15%,
Readability 10%). Rules drive the five non-accuracy scores; Accuracy is the share
of checked claims that a fetched source supported (`Not checked` when
fact-checking could not run, or no claims were detected).

**A high score can never hide a critical factual error:**

- If any checked claim is **contradicted**, it is listed as a critical error, the
  overall score is capped at **40**, the run status shows an error, and the export
  button changes to *Export anyway (unresolved critical errors)* with a second
  acknowledgement tick box. Both boxes must be ticked; the book is never described
  as factually verified.
- If fact-checking was attempted but could not retrieve or evaluate sources, the
  overall score is capped at **60** and the report asks for manual verification.
- The AI editor's comments stay advisory and are never counted as factual proof.

### Step 5 — Your review, approval and the PDF

Nothing is saved automatically. The draft, toolkit and report stay on screen. You
must tick the box confirming you reviewed the report before the export button
unlocks. If contradicted factual claims are still unresolved, the button reads
*Export anyway (unresolved critical errors)* and a second box must be ticked
acknowledging that the book needs manual correction before publishing. Unsupported
claims, unavailable reviews and other needs-attention issues do not lock the
button, but they stay listed in the report and the saved draft is marked as needing
attention — tick the box only after you have read them.

The PDF embeds its library details (title, subtitle, chapter list, toolkit title
and section headings) in its own metadata (`/Keywords`, as a `DPF-META:` token),
so the Product Library shows the right information without a companion `.txt`
file. Older PDFs without the token are read from their cover and contents pages
with `pypdf` (or from a pre-existing `.txt` if one is still there); no new `.txt`
files are written.

The PDF contains a cover page, an "About this book" page, a contents list, each
chapter (usually one page), the Toolkit appendix, and — for Pakistan job-search
books — a short list of verified resource websites. Every page carries a footer
with a page number.

The file is saved in the `products/` folder with a timestamp, for example
`My_Book_Title_20261129_143000.pdf`.

---

## 5b. The automatic repair pipeline (`produce_product`)

The app does not stop at the first imperfect draft:

1. **Chapters** — each chapter is written (up to 3 attempts), then checked with
   the fast rule set. If a blocking issue is found (for example a missing example,
   an unlabelled figure, a formatting glitch, a real university or company named
   in a fictional sample, an invented job-portal name, a cut-off example label, a
   "hundreds of applicants" claim, a web address or named real commission, or an
   unfinished letter template), the chapter
   is rewritten with the list of problems, and the rewrite is kept only when it
   has fewer problems.
2. **Toolkit** — generated and scored; retried up to 3 times with corrections
   until complete.
3. **Full review** — rules, the new plan/depth/exercise/repetition checks, the
   source-backed fact-checker (not for children's stories) and the AI editor.
4. **Repair rounds** — any remaining *blocking* issue (a HIGH/MEDIUM rule-check
   problem from the categories in `AUTO_FIX_CATEGORIES`, including missing
   exercises, missing promised sections, generic advice, repetitions and
   unsupported/contradicted factual claims) is repaired: the chapter or toolkit
   is rewritten with the original chapter plan, the checked source URL and any
   evidence quote. A repaired chapter is fact-checked again and the rewrite is
   kept only if it reduces blocking issues **and** does not increase critical
   contradictions. The whole book is reviewed again, up to two rounds. A critical
   contradiction that survives is never silently approved.
5. **Final report** — the six scores, critical error list and claim-by-claim
   evidence are returned with the book (`quality_report`, `fact_report`).

The AI editor's semantic comments (for example "this claim needs a source") stay
advisory and are shown to you in the report, so the pipeline never loops forever
on a matter of opinion. AI comments are tagged internally, so even one whose
category matches a rule check can never start a repair round. When the run ends, the status line says whether the quality
gate passed or how many problems still need your eyes.

---

## 6. The three pages

| Page | What it does |
|---|---|
| **Create Product** | The main form: creation mode, category, chapter count, then the draft and quality report. |
| **Product Library** | Lists every PDF in `products/`, newest first, each with a download button. |
| **Settings** | Choose the AI provider, pick the Groq model from your account, edit the Ollama or custom API details, and run a real connection test. |

The three pages are chosen from a **top menu**: a row of large pill tabs
(Create Product, Product Library, Settings) under the app name, so the whole
width is free for the content and there is no sidebar. The top bar also shows
the active AI provider and model. In the Category dropdown, choosing anything
other than *E-book* currently shows "Only the E-book category is available
right now."

---

## 7. Choosing and configuring the AI provider

Open **Settings** in the sidebar. The provider choice and model are saved to
`config.json`, so you only set it up once. The Groq key is **not** saved there — it
is read from `.env`.

### To use Groq (the default)

1. Put `GROQ_API_KEY=your-key` in `.env` (see section 2, Option A).
2. Select **Groq (cloud API)** as the provider.
3. Pick a **Groq model** from the dropdown. The list is read live from your Groq
   account, so only models you can actually use are offered (the default is
   `openai/gpt-oss-120b`; `openai/gpt-oss-20b` is faster, and `qwen/qwen3.8-27b`
   is another good option).
4. Leave **Reasoning effort** at *low* unless you want the gpt-oss models to think
   longer (this only applies to gpt-oss models; it is ignored for others).
5. Press **Save settings**, then **Test connection**.

The test first checks that the model is in your account's model list, then sends a
tiny real request ("reply with the word ready"). If something is wrong you get a
readable message instead of a crash.

### To use Ollama

1. Select **Ollama (local)** as the provider.
2. Leave the endpoint as `http://localhost:11434/api/generate` unless you changed it.
3. Set the model name to something you have pulled, e.g. `qwen3:4b-instruct`.
4. Press **Save settings**, then **Test connection**.

### To use a custom API

1. Select **Custom API (OpenAI-compatible)** as the provider.
2. Enter the **API base URL** — for example `https://api.openai.com/v1`.
   The `/chat/completions` part is added automatically, and it is safe to paste
   the full URL too.
3. Enter the **API model name** — exactly as your provider spells it.
4. Paste its **API key** (leave empty to keep a previously saved one, or for a
   local server that needs no key).
5. Press **Save settings**, then **Test connection**.

### About the "JSON mode" checkboxes

The planning and quality-check steps ask the AI for structured JSON. Groq supports
JSON mode for the models above; if a model ever rejects it, the app retries the
request once without JSON mode and extracts the JSON from plain text instead. The
checkboxes in Settings turn JSON mode off entirely if you ever need to.

### How Groq errors are handled

| Situation | What you see |
|---|---|
| No key in `.env` | "No Groq API key found. Add GROQ_API_KEY to the .env file…" |
| Key rejected (HTTP 401) | "Wrong API key: Groq rejected the key in .env (HTTP 401)…" — not retried |
| Model not available to the account (HTTP 404) | "…the model '…' is not available to this account. Pick another model in Settings." — not retried |
| Per-minute rate limit (HTTP 429) | The app reads Groq's "Please try again in 2.1s" hint and waits automatically (up to 8 waits), then continues |
| Daily limit used up (tokens/requests per day) | A single clear message with the reset time; no pointless retries |
| Timeout | "Groq took too long to respond. Please try again." — retried |
| Connection failure | "Cannot connect to Groq. Check your internet connection and try again." — retried |
| Empty reply, or the reply stopped at the token limit before any visible text | A clear message; the request is retried |

### Environment variables

| Variable | What it sets |
|---|---|
| `GROQ_API_KEY` | **Your Groq API key** (normally in `.env`; a real environment variable of the same name also works) |
| `DPF_PROVIDER` | `groq`, `ollama` or `custom` |
| `DPF_GROQ_MODEL` | Override the Groq model |
| `DPF_GROQ_REASONING_EFFORT` | `low`, `medium` or `high` |
| `DPF_API_BASE_URL`, `DPF_API_MODEL`, `DPF_API_KEY` | The custom API settings |
| `DPF_OLLAMA_URL`, `DPF_OLLAMA_MODEL` | The Ollama settings |

### Defaults you can change in the code

These are near the top of `app.py` in the **CONFIGURATION** section:

| Setting | Default | What it controls |
|---|---|---|
| `DEFAULT_CONFIG` | Groq on, `openai/gpt-oss-120b`, reasoning effort `low` | The values used before you save anything. |
| `GROQ_TIMEOUT` | 300 seconds | How long one Groq request may take before it is treated as a timeout. |
| `CATEGORIES` | E-book, Planner, etc. | The list in the Category dropdown. |
| Chapter slider | 1–6, default 3 | Edit the `st.slider` numbers in `home_page` to allow more chapters. |
| `BRIEF_BASE_TOKENS`, `BRIEF_TOKENS_PER_CHAPTER` | 2200 + 900 per chapter | How much room the book plan gets before it can be cut off. |
| `BRIEF_MAX_TOKENS` | 10000 | Hard ceiling for the book plan reply. |
| `CHAPTER_SECTION_TOKENS` | 2600 | Output budget for each part of a chapter. |
| `CONTINUATION_ROUNDS` | 4 | How many times a cut-off section is continued before giving up. |
| `OLLAMA_NUM_CTX` | 16384 | Ollama's context window. Raise it for very long books. |


---

## 8. Troubleshooting

| Problem | Likely cause and fix |
|---|---|
| "No Groq API key found" | Create `.env` next to `app.py` (copy `.env.example`) and put your key after `GROQ_API_KEY=`. Save the file, then press **Test connection**. |
| "Wrong API key: Groq rejected the key in .env (HTTP 401)" | The key is wrong, expired or revoked. Create a new key at console.groq.com/keys and update `.env`. |
| "…is not available to this account" (HTTP 404) | Pick another model in Settings — the dropdown only lists models your account can use. |
| "Groq rate limit reached (HTTP 429)" | You hit a Groq limit. Per-minute limits are waited out automatically. For a daily limit the message includes the reset time: wait, or choose a smaller/faster model such as `openai/gpt-oss-20b` in Settings. |
| "Groq took too long to respond" | A slow connection or a very large request. Try again, or pick a smaller model. |
| "Cannot connect to Groq" | Check your internet connection. |
| "Groq hit the token limit before writing any visible answer" | The model spent its budget on reasoning. Try again, or set Reasoning effort to *low* in Settings. |
| "Cannot connect to Ollama" | Only relevant if you chose Ollama as the provider. Open the Ollama app and try again. |
| "Model qwen3:4b-instruct was not found" | Run `ollama pull qwen3:4b-instruct` in a terminal, or change the model name in Settings. |
| "No API base URL is set" | Open Settings and fill in the custom API base URL. |
| "No API model name is set" | Open Settings and enter the provider's model name. |
| "The custom API returned HTTP 401" | Custom API only: wrong key. Check it, then press Save settings. |
| "The custom API returned HTTP 404" | Custom API only: wrong base URL or model name. Check the provider's documentation. |
| "The custom API returned HTTP 429" | Custom API only: rate limited or out of credit. Per-minute limits are waited out automatically; daily limits show the reset time. |
| "Cannot reach the custom API" | Custom API only: check the base URL and your internet connection. Local servers must be running. |
| Errors mentioning JSON | Untick the matching **JSON mode** checkbox (Groq or custom API) in Settings and try again. |
| "The AI generated an incorrect number of chapters" | Small models sometimes miscount. Just click Create again. |
| "Chapter appears incomplete" | The model stopped early and could not continue. Try again, or use fewer chapters. |
| A chapter stops mid-sentence | The app now continues automatically. If it still happens, raise `CHAPTER_SECTION_TOKENS` and `CONTINUATION_ROUNDS` near the top of `app.py`. |
| Generation is very slow | With Ollama this is normal for a 3–6 chapter book (5–20 minutes). With Groq a one-chapter book takes seconds; if Groq is waiting on a rate limit the app pauses and continues by itself. |
| "The AI quality checker could not reliably review…" | The reviewing pass failed. Review that chapter yourself before approving. |
| App opens but the page is blank | Give it a few seconds, then refresh the browser tab. |
| You want to reset all settings | Delete `config.json` and restart the app. |


---

## 9. Honest limitations

- **The AI can be wrong.** The quality report helps, but it does not prove facts
  are correct. Only claims listed as **Verified** have a fetched source with an
  exact quotation; **Unsupported** means no fetched source established the claim
  (which is not proof it is false), and **Contradicted** means a fetched source
  explicitly says something different. Always read before you publish or sell.
- **Fact-checking samples claims and needs the web.** It checks at most 4 claims
  per chapter (16 per book), chosen as externally checkable rules, numbers and
  procedures; advice and general prose are not fact-checked. Search engines may
  sometimes block automated queries (bot challenges) or an official site may not
  be indexed; in that case claims stay `unsupported` and, if nothing could be
  searched at all, the report marks fact-checking as unavailable and caps the
  overall score at 60. Wikipedia is used only as a reference fallback when no
  official page is found. Local or very recent rules may still need a manual look
  at the official site. When the main search engines are bot-challenged, the
  fallback can return loosely related pages; the verdicts then come back mostly
  `unsupported`, Accuracy drops to 0, and the report should be treated as a prompt
  for manual verification rather than a clean bill of health.
- **The AI editor needs provider quota.** If the model's daily allowance runs out
  during a long run, the final AI review cannot finish; affected chapters are
  marked `review_unavailable` (HIGH) and the book needs a manual read (or a re-run
  after the quota resets). Deterministic rule checks and the export gate still work.
- **Repetition detection is deliberately conservative.** Chapters are flagged for
  repetition when three or more open with the same distinctive phrase or when the
  overlap between chapters is high; two chapters sharing a single opening word is
  not flagged.
- **Library metadata for older PDFs is best effort.** PDFs saved by this version
  carry their own metadata. PDFs saved before this change have no embedded token,
  so the library reads their cover/contents pages; a missing toolkit title or
  section list for such old files is expected.
- **Model quality matters a lot.** A small local model follows structure well but
  its writing can be plain, and a cheap cloud model may trip the strict JSON and
  chapter-count checks more often. Better models cost more but fail less.
- **The strict checks are deliberate.** If the AI returns placeholder text, the
  wrong number of chapters or broken JSON, the draft is rejected rather than saved.
  Expect to click Create more than once with weaker models.
- **Fixed topic area.** The app is built for non-fiction e-books, with a
  Pakistan/PKR default context. Other product types in the dropdown are placeholders.
- **No editing inside the app.** To fix a chapter you must currently regenerate the
  book; there is no text editor for individual chapters.
- **Your Groq key lives in `.env`** in plain text on your own computer (that is how
  local apps read secrets), but it is never written into `app.py`, `config.json`,
  logs or the screen, and `.gitignore` keeps it out of git. Anyone who can read
  your user folder can read `.env`, so keep the folder private and never paste the
  key into chats, screenshots or code. If you ever use the optional Custom API
  provider, a key typed there is saved in `config.json`; prefer `.env`.
- **One big file plus three helpers.** Most code is still in `app.py` (easy to
  follow for a beginner, but large); the quality system is split into
  `quality_checks.py`, `quality_scoring.py` and `quality_verifier.py`. `pypdf` is
  required in `requirements.txt` for reading fetched PDF sources and older PDFs.

---

## 10. For the curious: the main functions at a glance

| Function | Purpose |
|---|---|
| `main` | Entry point; draws the sidebar and picks which page to show. |
| `home_page` | The creation form; calls `produce_product`. |
| `produce_product` | Runs the whole pipeline with retries and repair rounds. |
| `choose_automatic_idea` / `AUTOMATIC_IDEAS` | Picks a fresh product idea for Automatic mode: built around the user's topic hint if given, otherwise a random idea from the bank that is not published or already tried this session. |
| `load_config` / `save_config` | Read and write `config.json`, with environment overrides. |
| `ask_ai` | Sends one prompt to the selected provider, with retries and rate-limit waits. All AI stages use this. |
| `ask_groq` | The Groq implementation, using the official `groq` SDK. |
| `groq_api_key` / `groq_client` | Read `GROQ_API_KEY` (local mode: `.env`/environment; public mode: the server's `GROQ_API_KEY` environment variable or Streamlit secrets only) and build the SDK client on the server. |
| `list_groq_models` | Lists the models available to your Groq account. |
| `ask_ollama` / `ask_custom_api` | The optional Ollama and custom-API implementations behind `ask_ai`. |
| `check_ai_connection` / `check_groq` | The Settings "Test connection" button. |
| `create_product_brief` | Asks the AI to plan the book, then validates the plan. |
| `generate_chapter` / `repair_chapter` | Write one chapter, and rewrite it to fix listed problems. |
| `generate_toolkit` / `review_toolkit` | Write and check the practical toolkit appendix. |
| `review_product` | Runs all quality checks (rules, plan/depth/repetition, readability, fact verdicts, AI editor) and returns a list of issues. |
| `check_arithmetic` / `check_country_references` / `check_repetition` | Rule-based checks. |
| `check_plan_coverage` / `check_content_depth` / `check_structure_and_repetition` | New checks in `quality_checks.py` (plan vs finished chapter, exercises, promised deliverables, depth, repetition). |
| `FactVerifier` / `web_search` / `fetch_source` / `quote_found_in_source` | Source-backed fact verification in `quality_verifier.py`. |
| `fact_check_issues` / `compute_quality_scores` / `check_readability` | Turn verdicts into issues, compute the six scores and caps (`quality_scoring.py`), and judge readability. |
| `_resources_for_brief` | Returns the verified resource list only for Pakistan job-search books. |
| `create_pdf` / `save_product` / `product_metadata` / `_read_pdf_metadata` | Build and store the finished PDF with embedded library metadata; read metadata back (embedded, then legacy cover/contents pages). |
| `show_quality_report` / `show_pending_product` | On-screen review, six-score panel, fact evidence, critical-error gate and approval step. |
| `library_page` / `settings_page` | The other two pages. |

---

*Built with [Streamlit](https://streamlit.io) (the interface),
[ReportLab](https://www.reportlab.com) (the PDF), the official
[Groq Python SDK](https://github.com/groq/groq-python) with
[python-dotenv](https://github.com/theskumar/python-dotenv) (cloud AI), and
optionally [Ollama](https://ollama.com) (local AI) or any OpenAI-compatible API.*

## Starting on Windows

Run `./run_factory.ps1` from the project folder. This launcher uses the local
portable Python 3.13 runtime and the existing dependencies in `.venv`.
The original virtual-environment launcher may fail if its Windows Store Python
installation is unavailable.

Run the offline validation regressions with
`./.runtime/python.exe -m unittest discover -s tests -v`.

The saved Pakistan public-sector PDF still needs manual review. The chapter 4
STAR example is incomplete, and source verification and AI review may be
limited by external service availability and provider quotas.

---

## Publishing it as a public website

The same `app.py` can run as a shared public website where **visitors never
enter or supply an API key**. The owner configures one Groq key on the server
and product creation works for everyone who opens the site.

### Where the owner configures the server key

In public mode the app reads `GROQ_API_KEY` from the server's environment
configuration only, in this order:

1. **A real `GROQ_API_KEY` environment variable** set in the hosting
   dashboard or the server's environment (Render: service -> **Environment**;
   Docker: `-e GROQ_API_KEY=...`; systemd, shell, etc.). Also set
   `DPF_PUBLIC_MODE=1` there so public mode is on from the first request.
2. **`GROQ_API_KEY = "gsk_..."` in Streamlit secrets** (the app's **Secrets**
   box on Streamlit Community Cloud: your app -> **⋮** -> **Settings** ->
   **Secrets** -> Save; locally `.streamlit/secrets.toml`). Adding this one
   secret also turns public mode on by itself, so on Streamlit Community
   Cloud the key is the only thing to add.

Never put the key in `app.py`, `config.json`, `.env`, the GitHub repository,
or any file visitors can download. The local `.env` file is ignored in
public mode; if a real environment variable and a secret are both set, the
environment variable wins.

### What visitors experience in public mode

- **No key prompt anywhere.** Settings has no API key field, there is no
  "Add your API key" step, and nothing asks a visitor to get or paste a key.
  The browser session, cookies and page source hold no key and cannot
  override the server key.
- **Every AI request runs on the server.** Product creation calls Groq from
  the server through the official `groq` SDK using the server key. The key is
  never sent to the browser, written to a file, logged or placed in an error
  message; error details are redacted before they are shown.
- **Clear error if the server key is missing or fails.** Without a server
  key, pressing **Create e-book** shows "Product creation is temporarily
  unavailable: the site's AI key is not configured on the server. Please try
  again later or let the site owner know." and the header says "Public
  version — product creation is temporarily unavailable." If Groq rejects
  the key, the message says the site's AI key was rejected (HTTP 401) and to
  try later or tell the site owner. Rate limits, timeouts and connection
  problems keep their usual readable messages.
- **Shared quota.** Anyone with the link can spend the key's Groq quota;
  revoke or replace the key in the server configuration at any time.
- **Private books.** Nothing is written to the shared `config.json`;
  settings live in the visitor's session. The provider is fixed to Groq (no
  Ollama, no custom API). Each session gets its own private temporary folder
  for generated books (`dpf_books_*` in the system temp directory), so
  visitors cannot see each other's PDFs and the local `products/` folder is
  never shown or touched.

### Try public mode on your own computer first

```powershell
# Public mode with the key set only for this terminal session. The .env key
# is ignored in public mode, so pass the key as an environment variable.
$env:DPF_PUBLIC_MODE = "1"
$env:GROQ_API_KEY = "gsk_..."   # your key; do not save this line in a file
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Or put `GROQ_API_KEY = "gsk_..."` in `.streamlit/secrets.toml` (never upload
that file) and run with `$env:DPF_PUBLIC_MODE = "1"` (optional in that case:
the secret turns public mode on by itself). Open the app: the header reads
"Public version — ready to use with the site's shared Groq key.", Settings has
no key field, and creating an e-book works without entering a key. Remove the
key and restart to see the "temporarily unavailable" message; nothing should
change in `config.json` or `products/`.

### Temporary public link right now (no account needed)

A Cloudflare quick tunnel gives an instant public `https://....trycloudflare.com`
link while this computer and the two commands below keep running. The address
is random and changes every time. Use two terminals in the project folder:

```powershell
# Terminal 1: a public-mode copy on port 8502 (your normal local copy on 8501
# is untouched and can run at the same time)
$env:DPF_PUBLIC_MODE = "1"
$env:GROQ_API_KEY = "gsk_..."   # your server key; lets visitors create directly
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502 --server.headless true
```

```powershell
# Terminal 2: the tunnel (prints the https://....trycloudflare.com address;
# if the file is missing, download cloudflared-windows-amd64.exe from the
# Cloudflare cloudflared GitHub releases page first)
& "$env:TEMP\opencode\cloudflared.exe" tunnel --url http://localhost:8502
```

Anyone with that link can create e-books right away using the server key from
Terminal 1 (or from `.streamlit/secrets.toml`); visitors are never asked for a
key. Stop both commands (or shut the PC down) and the link stops working.

### Put it online permanently with Render (https://render.com/)

Render runs a Streamlit app straight from a repository; the included
`render.yaml` already contains the build and start commands.

1. **Put the code in a GitHub repository** (create the repository on GitHub,
   then upload the project or push it from Git). Do **not** upload `.env`,
   `config.json`, `products/`, `.venv/`, `.runtime/` or
   `.streamlit/secrets.toml` - `.gitignore` already lists them. Double-check
   that no `gsk_...` key appears in any tracked file before pushing.
2. Sign in at https://render.com/ and choose **New -> Blueprint**. Pick the
   repository; Render reads `render.yaml` and creates a free Python web
   service.
   (Manual alternative: **New -> Web Service**, same repository, build command
   `pip install -r requirements.txt`, start command
   `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`,
   health check path `/_stcore/health`, and environment variable
   `DPF_PUBLIC_MODE=1`; optionally `PYTHON_VERSION=3.13.4`.)
3. Add the server key in Render: open the service -> **Environment** -> add
   `GROQ_API_KEY` with your key as the value (keep `DPF_PUBLIC_MODE=1` from
   `render.yaml`), then save; Render redeploys automatically. The key stays
   on the server and is never shown to visitors. Do not commit the key to
   the repository and do not put it in `.env`. (On a host that offers
   Streamlit secrets instead, such as Streamlit Community Cloud,
   `GROQ_API_KEY` in the Secrets box works too and turns public mode on by
   itself.)
4. When the deploy finishes, open the `https://quillio.onrender.com` address
   (the service name is set in `render.yaml`; if Render says the name is
   already taken, change it to e.g. `quillio-app` before applying). The
   header should read "Public version — ready to use with the site's shared
   Groq key." Press **Create e-book** to confirm it works; no visitor is
   asked for an API key. If the header says product creation is temporarily
   unavailable, the `GROQ_API_KEY` environment variable is missing or has a
   typo — fix it and let Render redeploy.
5. Want a short custom domain such as `quillio.page`? Buy it from any
   registrar, then in Render open the service -> **Settings -> Custom Domains**
   and follow the DNS instructions. (Possession of a domain cannot be checked
   from here; `quillio.page` had no DNS records when checked.)

### What to expect from the free Render tier (honest limits)

- The free instance **sleeps after about 15 minutes without traffic**; the
  next visit takes up to a minute to wake it up.
- Generated books live in the server's temporary folder, keyed to the browser
  session. They are not shared, but a book from an ended session is only
  removed when the instance restarts or the disk is recycled. There is no
  login, no per-visitor quota and no abuse protection beyond Groq's own
  per-key limits.
- Books still need a human read before publication. The automated quality
  scores are a review aid, not proof of accuracy or commercial readiness.
