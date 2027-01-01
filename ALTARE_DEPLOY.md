# Deploying Quillio on Altare

[Altare](https://altare.gg) App Hosting runs Python/Streamlit apps from a GitHub
repository, gives each app an HTTPS address under `go.altare.global`, and keeps
it online around the clock. The Always Free tier (4 GB RAM, 125% CPU, 15 GB
disk, 1 server slot) is more than enough for Quillio.

This repository already has what Altare needs:

- `requirements.txt` — Python dependencies (Streamlit, Groq, ReportLab, ...).
- `Procfile` — start command:
  `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
- `.streamlit/config.toml` — light theme.
- No keys or local files are committed (`.gitignore` keeps `.env`, `config.json`,
  `products/`, `.venv/` and `.streamlit/secrets.toml` out).

## Steps

1. Sign in at <https://console.altare.gg>.
2. **Apps → New app → GitHub repository**. Connect GitHub and pick
   `hamdantco/quillio` (or paste the public repository URL), branch `main`.
3. Check **Build and run**: Python 3.13, root directory `/`, start command
   from the `Procfile` above. Altare detects Streamlit on its own too.
4. **Variables** (Deployments → Settings): add

   | Name | Value |
   |------|-------|
   | `GROQ_API_KEY` | your Groq key (paste it in the Altare console only — never commit it) |
   | `DPF_PUBLIC_MODE` | `1` |

   `DPF_PUBLIC_MODE=1` makes Quillio read the server-side key only, ignore any
   `.env`/`config.json`, hide Ollama / custom API, and give every visitor a
   private temporary products folder.
5. **Health check path** (Deployments → Settings → Health and caching):
   `/_stcore/health`
6. Pick a region and size within the free tier, then create the app. The first
   deploy starts right away.
7. Open the HTTPS address Altare gives you (for example
   `https://quillio.go.altare.global`). That is the live Quillio site.

Every later push to `main` deploys automatically.

## Notes

- In public mode with no `GROQ_API_KEY` configured, visitors see the clear
  "product creation is temporarily unavailable" message instead of being asked
  for a key. Visitors never enter or see a key.
- The app listens on `0.0.0.0` and the `$PORT` environment variable Altare
  provides, as Altare requires.
- Altare is a separate host from Hostinger and Streamlit Community Cloud; the
  same repository can keep serving `quillio.streamlit.app` as well.
