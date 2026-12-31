# Moving Digital Product Factory to another PC

Follow these steps in order. Total time is roughly 20 minutes, most of it
downloads.

> **Groq is now the default AI provider.** The app no longer needs Ollama unless
> you choose to use it. On the new PC, copy your **`.env`** file into the project
> folder too (it holds `GROQ_API_KEY=...` and is never committed to git). If you
> prefer not to move the key, create a fresh `.env` from `.env.example` and paste
> a new key from https://console.groq.com/keys. The Ollama steps below (Ollama
> install, `setup_ollama.ps1`, `ollama pull`) are optional and only needed if you
> select **Ollama (local)** in Settings.

---

## What you need on the PC first

1. **Windows 10 or 11** (64-bit). You already have this.
2. **Python 3.13** — download from https://www.python.org/downloads/
   - During install, **tick "Add python.exe to PATH"** on the first screen.
     This is the step people miss.
3. **Ollama** — download from https://ollama.com/download
   - Install it, then leave it running. It puts an icon in the system tray
     near the clock.

Nothing else. Streamlit, PDF generation and everything else is installed by
Python in step 3 below.

---

## Step 1 — Copy the project folder

Copy the whole `DigitalProductFactory` folder to the PC, for example to:

    C:\Users\YOURNAME\Documents\DigitalProductFactory

**Skip the `.venv` folder.** That folder is the Python environment built for
*your laptop's* Python install. It will not work on a different machine, and it
is 358 MB. Copying it just wastes time and can cause confusing errors.

Everything else copies normally — `app.py`, `requirements.txt`, `.env`,
`.env.example`, `config.json`, `setup_ollama.ps1`, the `.streamlit` folder and
your `products` folder.

---

## Step 2 — Open a terminal in the project folder

Open the project folder in File Explorer, click the address bar at the top,
type `powershell` and press Enter.

A blue or black window opens, already pointed at the right folder. Check the
path in the window matches where you copied the project.

---

## Step 3 — Create the Python environment and install packages

Copy these two lines one at a time:

    python -m venv .venv

    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

The first takes a few seconds. The second downloads about 35 packages and
takes 2-5 minutes depending on your connection.

If `python` is not recognised, Python was installed without the PATH option.
Reinstall it and tick that box.

---

## Step 4 — Download the AI model

Copy this line:

    ollama pull qwen3:4b-instruct

It downloads 2.5 GB. This is the accurate model — the one the app is tuned for.

Do **not** use a bigger model like a 13B. The 1660 Ti has 6 GB of video memory
and only the 4B fits with room to spare. A bigger model spills into slow system
RAM and ends up slower than your laptop.

---

## Step 5 — Configure Ollama for this graphics card

Copy this line:

    powershell -ExecutionPolicy Bypass -File .\setup_ollama.ps1

It applies a few settings that suit a 6 GB card: keeps the model loaded between
chapters, uses a smaller memory cache, and runs one request at a time.

**Important:** after it finishes, quit Ollama from the system tray
(right-click the tray icon, choose Quit) and start it again from the Start menu.
The settings only take effect after a restart.

---

## Step 6 — Check the GPU is really being used

Copy this line:

    ollama ps

You should see `qwen3:4b-instruct` in the list with **100% GPU** in the
PROCESSOR column.

If it says **100% CPU**, the model is not on the graphics card. Stop and tell me
before generating anything — otherwise it will be slower than your laptop.

If the list is empty, the model is not loaded yet. Run the app once and it will
load; check `ollama ps` again afterwards.

---

## Step 7 — Start the app

Copy this line:

    .\.venv\Scripts\python.exe -m streamlit run app.py

Your browser opens at http://localhost:8501 automatically. If it does not, open
that address yourself.

---

## Everyday use after the first time

You do not need to repeat steps 1-6. On a normal day:

1. Make sure Ollama is running (tray icon near the clock).
2. Open a terminal in the project folder.
3. Run:

       .\.venv\Scripts\python.exe -m streamlit run app.py

To stop the app, press `Ctrl+C` in that terminal window.

---

## What to expect

Measured on a laptop with no working graphics card, one chapter took about
12 minutes. On the 1660 Ti expect roughly 1-2 minutes per chapter, so a
3-chapter book should finish in around 5 minutes.

Those PC figures are an estimate from the card's specs — I could not measure
that machine. Check real numbers on your first run.

---

## If something goes wrong

**"python is not recognized"** — Python was installed without PATH. Reinstall
and tick "Add python.exe to PATH".

**"ollama is not recognized"** — Ollama is not running, or the terminal was
opened before installing it. Close and reopen the terminal, and start Ollama
from the Start menu.

**`ollama ps` shows 100% CPU** — the model did not fit on the GPU, or Ollama was
not restarted after step 5. Quit and restart Ollama, then check again.

**The app says "model not found"** — run `ollama pull qwen3:4b-instruct`
again. This means the download did not finish.

**Generation is very slow** — this is almost always the CPU fallback above.
Check `ollama ps` first, before changing anything else.
