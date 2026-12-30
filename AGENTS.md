# Instructions for a coding agent (Antigravity, Claude Code, Cursor)

This is a finished, tested project. Your first job is to run it, not to rewrite it.

## Run

1. Check `node --version` is 20 or newer.
2. `node server/server.mjs` and open the printed address. Nothing needs installing: `dist/` is built.
3. Only if you will change code: `npm install`, then `npm run dev` (port 5173).

## Check after any change

    npm test                 # 19 server checks, all must pass
    node tests/keys.mjs      # must print two empty lists
    npm run build
    # optional browser walk-through of every role (needs Python Playwright):
    #   pip install playwright && python -m playwright install chromium
    #   PORT=8791 DATA_DIR=./data/test node server/server.mjs   (in another terminal)
    #   python tests/flow.py http://localhost:8791

`tests/flow.py` must end with `steps passed: 16` and `errors: 0`. Use an empty DATA_DIR for it.

## Rules

- Keep every screen text in `shared/i18n.js` or `src/strings.js` in English, Telugu and Hindi.
- Permissions live in `shared/events.js` and are enforced by both the browser and the server.
- Do not edit `src/assets/model.bin` or `model.json` by hand; see `ml/README.md`.
- Do not add claims the code does not back: satellite values are simulated, the AI does not detect
  disease before symptoms, and the accuracy figures shown in the app are measured ones.
- Keep secrets in environment variables; `data/` is not committed.
