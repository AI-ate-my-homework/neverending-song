# The Neverending Song

Call an AI bandleader, sing five bad seconds, and hear yourself in the band. Every caller who says yes becomes one more
voice in a song that never ends.

Made for the Twilio Voice AI Hackathon.

## How a call works

```mermaid
flowchart LR
    P[Caller] --> R["Conversation Relay<br/>Barnaby talks and listens"]
    R -- end --> N["/next decides the next step"]
    N --> S["Media Streams<br/>count-in, raw singing, mix"]
    S -- close --> N
    N --> R
    S <--> E["Music engine<br/>find notes, tune, time, mix"]
    R <--> C["Claude writes his lines<br/>(scripted lines if unavailable)"]
    R -- "clear yes" --> D[("Waiting voices")]
    D -- "a person approves" --> W["The public song"]
    W --> E
```

Conversation Relay gives text only, so the tune would be lost. Media Streams gives raw audio but no conversation.
The call switches between them through the `<Connect action>` URL.

| Folder | What it does |
|---|---|
| `song/` | The music engine: hears the notes, tunes and times them, plays the band, mixes |
| `server/` | Twilio webhooks and sockets, Barnaby, consent, limits, the web page and the approval page |
| `tests/` | Engine tests and `fake_twilio.py`, a pretend Twilio with scripted callers |
| `bench/` | Benchmark on public recordings of real voices, with results |
| `studio.py` | Try the engine with your own microphone: `python studio.py` |

## Try the engine without a phone

Python 3.12 or newer.

```
python -m venv .venv
.venv\Scripts\activate          (Windows)      source .venv/bin/activate   (Mac, Linux)
pip install -e ".[dev]"
python -m song demo
python -m pytest -n 4
```

## Run the phone line

1. Copy `.env.example` to `.env` and fill it in. The server refuses to start with missing secrets.
2. Put the server on a public HTTPS address. It needs one always-on instance and a folder that survives restarts
   (`DATA_DIR`). There is a `Dockerfile`.
3. In the Twilio Console, accept the AI features addendum under Voice settings. Conversation Relay needs it.
4. On your Twilio number set **A call comes in** to `https://YOUR-HOST/voice` (POST) and
   **Call status changes** to `https://YOUR-HOST/status` (POST).
5. `python -m server`, then call the number. New voices wait for you at `https://YOUR-HOST/admin`
   (any user name, password from `.env`).

A `ANTHROPIC_API_KEY` is optional. The default model is `claude-opus-5-6`; change it with `HOST_MODEL`. If a request is
declined by a safety check, Anthropic's server-side fallback answers with another Claude model.

## Privacy and safety

- A voice is kept only after a plain "yes" or pressing 1. Silence or anything unclear means no.
- A person approves every voice before it is public.
- "Delete my voice" or 9 deletes all of a caller's recordings, including from the public song.
- The database holds a keyed hash of the phone number, never the number. Callers with a hidden number are never kept,
  because we could not find their recording again to delete it.
- Webhooks must carry a valid Twilio signature, and each socket needs a one-time pass.
- Call length, calls per caller, calls at once and minutes per day are capped.

Barnaby tells every caller that he is an AI.

## Tests and results

See [docs/EVALUATION.md](docs/EVALUATION.md) for every scenario, the security review, and what has not been tested.

## Credits

The band is synthesised by this code. There are no samples and no existing songs.
Real-voice benchmark data, all CC BY 4.0 and not included here: vocadito (Zenodo 5578807), the AVP-LVT Vocal
Percussion Dataset (Zenodo 5578744) and Google FLEURS. Details in [bench/RESULTS.md](bench/RESULTS.md).

MIT licence.
