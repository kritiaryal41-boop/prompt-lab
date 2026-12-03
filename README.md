# Prompt Lab

A single-purpose web app for experimenting with prompts and generation settings. It streams responses from Gemini and displays the input/output token counts and end-to-end response latency reported by the API.

## Features

- Editable system instruction and user prompt.
- Temperature slider from `0.0` to `1.0`.
- Maximum output tokens control from `1` to `8192`.
- Streaming response display with run metadata.
- Prompt presets for summarization, simple explanations, and JSON extraction.
- API key loaded server-side from `.env`; it is never sent to the browser.

## Setup on Windows

Open a terminal in the `rag-chatbot` project folder and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` in VS Code and put your active Gemini API key after `GEMINI_API_KEY=`. Keep `.env` private; it is excluded by `.gitignore`. Set `GEMINI_MODEL` there if you want to use another model available to your API key.

Start the app:

```powershell
python -m uvicorn main:app --reload
```

Open http://127.0.0.1:8000 in your browser. The server terminal must remain open while you use the app.

## Development checks

Install the optional test dependencies and run the focused API tests:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The tests mock Gemini, so they do not need an API key or make paid API requests.

## Suggested five-minute walkthrough

1. Choose each preset and point out how it changes the system instruction and user prompt.
2. Run the same prompt at a low temperature, then at a high temperature; compare response variation.
3. Lower the output-token limit and observe the response stop earlier.
4. Show the streamed response, token counts, latency, model, and submitted parameter values.
5. Explain that the server reads the API key from `.env`, while the browser only sends prompts and generation settings.

Token counts and latency are reported by the Gemini API when present in the final streaming usage metadata. A missing token count is displayed as unavailable rather than estimated.
