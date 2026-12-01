# How to run AI Doctor on your computer

This guide takes about 10 minutes. You don't need a GPU, a database, or to download any models.
The AI runs on Groq's free cloud API, so all you need is Python and a free Groq key.

> ⚠️ AI Doctor is an educational project, not a medical device. Don't use it for real medical decisions.

---

## What you need

| Requirement | How to check | Where to get it |
|---|---|---|
| **Python 3.10 – 3.13** | `python --version` | https://www.python.org/downloads/ (on Windows, tick **"Add Python to PATH"** during install) |
| **Git** (optional) | `git --version` | https://git-scm.com/downloads, or download the project as a ZIP instead |
| **A free Groq API key** | n/a | https://console.groq.com/keys |

---

## Step 1: Get the code

**Option A, with Git:**

```bash
git clone https://github.com/chaxhu/AI-Doctor.git
cd AI-Doctor
```

**Option B, without Git:** download the ZIP from GitHub (**Code → Download ZIP**) and unzip it.
Then open a terminal in the unzipped folder, the one that contains `pyproject.toml`.

> **Opening a terminal in a folder:**
> - On Windows, open the folder in File Explorer, click the address bar, type `powershell`, and press Enter.
> - On macOS, right-click the folder in Finder and choose **Services → New Terminal at Folder**.

---

## Step 2: Create a virtual environment

A virtual environment keeps this project's packages separate from the rest of your system.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

> If you see *"running scripts is disabled on this system"*, run this once and then try again:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
>
> If you have several Python versions installed, you can pick one explicitly: `py -3.12 -m venv .venv`

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Once it's active, your prompt starts with `(.venv)`. **Every later step assumes the venv is active.**
If you close the terminal, activate it again with the same command.

---

## Step 3: Install the app

```bash
python -m pip install --upgrade pip
pip install -e ".[app]"
```

This takes a few minutes. You may see yellow warnings about "License classifiers". They're harmless.

---

## Step 4: Add your Groq API key

1. Go to https://console.groq.com/keys, sign in (Google sign-in works), and click **Create API Key**.
   Copy the key. It starts with `gsk_`.
2. Create your config file by copying the template:

   - Windows: `copy .env.example .env`
   - macOS / Linux: `cp .env.example .env`

3. Open `.env` in any text editor (Notepad is fine) and paste your key after `GROQ_API_KEY=`:

   ```
   GROQ_API_KEY=gsk_your_key_here
   ```

   Don't add spaces or quotes. Save the file.

4. **Turn on the models the app uses.** Some Groq accounts block certain models by default.
   Open your project's model settings at https://console.groq.com/settings/project/limits
   (you need to be a project admin) and make sure these three are **enabled / not blocked**:

   | Model | Used for |
   |---|---|
   | `openai/gpt-oss-120b` | Text-only diagnosis |
   | `qwen/qwen3.8-27b` | Diagnosis with an image |
   | `whisper-large-v3` | Transcribing voice notes |

   If you skip this, text diagnosis may still work, but images and voice fail with a
   `403 ... is blocked at the project level` error.

> 🔒 Keep this key private. `.env` is already in `.gitignore`, so Git won't commit it. Don't share the file with anyone.

---

## Step 5: Check everything works

```bash
python scripts/check_setup.py
```

You should see `[ OK ]` lines and **"Everything checks out"** at the end.
Two `[WARN]` lines, for `speech_recognition` and `whisper`, are normal. Those are optional extras (see below).

---

## Step 6: Start the app

```bash
ai-doctor ui
```

Then open **http://127.0.0.1:7860** in your browser.

The app has four tabs:

- **Text**: type your symptoms.
- **Voice**: record or upload a voice note.
- **Image**: upload a photo, for example a skin rash.
- **Combined**: use any mix of the three at once.

To stop the app, press **Ctrl + C** in the terminal.

---

## Other ways to use it (optional)

```bash
# From the command line, without the browser
ai-doctor diagnose --text "I have a sore throat, fever and red eyes"
ai-doctor diagnose --image rash.jpg --text "itchy for three days"
ai-doctor transcribe assets/samples/patient_query_01.mp3

# REST API. Interactive docs at http://127.0.0.1:8000/docs
ai-doctor serve
```

**Share with someone on another network:** set `UI_SHARE=true` in `.env`, then run `ai-doctor ui`.
Gradio prints a temporary public `https://…gradio.live` link.

**With Docker instead of Python** (after Step 4):

```bash
docker build -t ai-doctor .
docker run --rm -p 7860:7860 --env-file .env ai-doctor
```

**Optional extras:**

- Recording from the microphone in the CLI: `pip install -e ".[mic]"`
- Offline transcription without Groq: `pip install -e ".[local-stt]"`. This also needs [ffmpeg](https://ffmpeg.org/download.html) and `STT_BACKEND=local` in `.env`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `'python' is not recognized` | Reinstall Python with **"Add Python to PATH"** ticked, or use `py` instead of `python` on Windows. |
| `'ai-doctor' is not recognized` | The venv isn't active. Run the activate command from Step 2 again. |
| `GROQ_API_KEY is not set` | Make sure the file is named exactly `.env`, not `.env.txt`, that it's in the project folder, and that the key has no quotes or spaces. In Notepad, choose "Save as type: All files". |
| `401` / `Invalid API key` | The key was copied incorrectly or revoked. Create a new one at console.groq.com/keys. |
| `403` / `model ... is blocked at the project level` | A project admin must enable that model at https://console.groq.com/settings/project/limits (see Step 4.4). |
| `404` / `model_not_found` | Groq retired the model. Open https://console.groq.com/docs/models, pick a current model, and set `DIAGNOSIS_MODEL` (it must accept images) and `TEXT_MODEL` in `.env`. |
| `429` / rate limit | The free Groq tier has per-minute limits. Wait a minute and try again. |
| `Address already in use` / port 7860 busy | Another copy is already running. Close it, or change `UI_PORT=7861` in `.env`. |
| Install fails on Python 3.14 | Use Python 3.10 – 3.13. On Windows: `py -3.13 -m venv .venv`. |
| Voice input doesn't work in the browser | Allow microphone access when the browser asks. Use `http://127.0.0.1:7860`, not your machine's IP address. |

---

## For developers

```bash
pip install -e ".[app,dev]"
pytest              # about 280 offline tests, no API key needed
```
