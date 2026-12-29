# Local-first fork of the conversation app

This fork of [pollen-robotics/reachy_mini_conversation_app](https://github.com/pollen-robotics/reachy_mini_conversation_app)
keeps every feature and reaches nothing on the internet unless you turn it on. It is the
conversation app [Reachy Mini Local Studio](https://github.com/MisterRat/Reachy_Mini_Local_Studio)
installs on the robot, next to the [local-first robot software](https://github.com/MisterRat/reachy_mini).

## What's different

Everything is in `src/reachy_mini_conversation_app/local_first.py`, with one-line hooks in Pollen's
files, so updates from Pollen merge cleanly. Offline mode is on unless `REACHY_MINI_OFFLINE=0`:

| Pollen's app | this fork |
|---|---|
| voice through Pollen's session server on Hugging Face (sends your HF token and the robot's hardware ID) | the built-in voice bridge with your own OpenAI-compatible servers (below), or your own [speech-to-speech](https://github.com/huggingface/speech-to-speech) server, default `ws://127.0.0.1:8765/v1/realtime` |
| web search, weather and Pollen-docs tools on Pollen's Hugging Face Spaces (a search sends what was asked) | skipped unless `REACHY_MINI_POLLEN_CLOUD_TOOLS=1` |
| `get_time` looks up your timezone from your public IP (`ipwho.is`) | the robot's own timezone |
| Silero speech-detection model downloaded from GitHub on first use | shipped in the package (checked against Pollen's pinned SHA-256) |
| Hugging Face downloads and telemetry | cache only, no telemetry |
| settings page open to every device on the network | other devices need the robot's access token (`Authorization: Bearer`, `X-Reachy-Token`, or open `…/?token=<token>` once); the robot itself never does |

These are defaults: a value you set in the environment, the instance `.env` or the settings
page wins. Choosing *Built-in server* in the app's own settings page goes back to Pollen's server
(not the same as Studio's *Built in* voice, which is the voice bridge below).

## Voice bridge: your own servers, no speech-to-speech server needed

Off until chosen (Studio: *Reachy's voice → Built in*; `voice_bridge.py`, settings in
`voice_bridge.json` in the app's folder). The bridge runs inside the app on the robot and does the
voice server's job, handing each step to servers you choose, all plain OpenAI-compatible HTTP:

```
microphone → speech detection (Silero, on the robot)
           → speech recognition  POST <speech recognition>/audio/transcriptions
           → AI model and tools  POST <AI model>/chat/completions (streamed)
           → voice               POST <speech>/audio/speech (with speed)
           → speaker
```

Speech recognition and speech fall back to the AI model's server when left empty. Any voice name
is passed on as written (Kokoro mixes such as `af_bella(.5)+af_sky(.5)` included). Nothing is
contacted but the addresses you set. Keeping the last few things heard as sound files (to check the
microphone) is off by default; at most 10 are kept, none older than 24 hours.

**An AI model that can't see pictures** still works: when the server refuses a picture, the bridge asks again
without it, and sends that model no more pictures and no `camera` tool until the app restarts. The model is told
that it can't see, so it doesn't guess.

## People Reachy knows

Off by default (`faces.py`). While Reachy talks on its own, it takes a photo every 3 seconds (the
camera never streams for this), finds faces (YuNet) and works out a faceprint (SFace): 128 numbers,
never a picture. Someone known gets greeted by name; someone new gets a hello, an introduction and
some small talk, and the AI saves what it learned with `remember_person`. Everything Reachy
remembers belongs to a person, in `faces/people.json` in the app's folder, readable only by the
app. While Studio runs, it does the face work on its own computer and the robot only takes the
photo.

## Web search and weather, from servers you choose

Pollen's search and weather tools run on Pollen's Hugging Face Spaces and are off here. The
fork's own two are off too until you give them an address; then they're offered to every
personality whose tools you haven't hand-picked (like Pollen's NFC personality tool).

| tool | needs | what leaves the robot |
|---|---|---|
| `local_web_search` | `REACHY_MINI_SEARCH_URL`: your [SearXNG](https://docs.searxng.org) with JSON results allowed | the search words, to your SearXNG only |
| `local_weather` | `REACHY_MINI_WEATHER_URL` ([Open-Meteo](https://open-meteo.com): self-hosted, or the public API, free, no key) and `REACHY_MINI_WEATHER_LOCATION` (`lat,lon`) | home's coordinates; place names only if you also set `REACHY_MINI_WEATHER_GEOCODING_URL` |

Optional: `REACHY_MINI_WEATHER_PLACE` (what to call home), `REACHY_MINI_WEATHER_UNITS`
(`fahrenheit` or `celsius`). See `.env.example`.

## Timers, lists, speaking first, not listening

`assistant.py` and three tools every personality gets:

- **`timers`** and **`lists`**: timers, alarms, reminders, shopping and other lists. The local-first
  robot software keeps them and rings by itself (`/api/agenda`), so they work with this app closed;
  the app sets them and says what they are for, once nobody is talking. With other robot software
  the two tools aren't offered.
- **`stop_listening`**: microphone and camera off in this app for some minutes, head down and
  antennas folded meanwhile. Ends by itself, by pushing an antenna, or from Studio; it outlives a
  restart of the app. (Video or hold-to-talk that someone starts in Studio is separate.)
- **Speaking first**: Reachy greets people it recognises by itself unless
  `REACHY_MINI_SPEAK_FIRST=false`, or it is within `REACHY_MINI_QUIET_HOURS` (`22:00-07:00`; none by
  default). What someone asked for, a timer or a reminder, is always said.

## The household: messages, briefing, calendar, follow-ups, news

`household.py`, `feeds.py`, `ics.py` and five tools, each offered only once it is set up:

- **`messages`** (with face recognition): "When you see Sam, tell him the parcel came." Reachy gives it
  the next time it sees Sam. With someone it doesn't know in view it only says there is a message.
- **`briefing`** (`REACHY_MINI_BRIEFING=true`): weather, calendar and reminders in short, by itself the
  first time it sees someone of the household between 5 and 12 o'clock, or when asked.
- **`read_calendar`**: read-only, from the calendar links in `calendar.json` (iCalendar; secrets, written
  by Studio, readable by the app only, never logged). Events are read live and never kept.
- **`follow_up`** (`REACHY_MINI_FOLLOW_UPS=true`): "How did the interview go?", at most one a day per person.
- **`news`** (`REACHY_MINI_NEWS_FEEDS`): headlines from the RSS or Atom feeds you choose.

Some people are marked as **household** in Studio. `REACHY_MINI_HOUSEHOLD_ONLY` (`calendar`, `lists`,
`timers`; default `calendar`) lists what only they may use. It is a convenience, not security: a face can be
mistaken, and with face recognition off Reachy can't tell people apart, so everyone may ask.

Messages and follow-ups are kept on the person's entry in `people.json` and deleted once said, after 30
days, or with the person.

## Reading books aloud

`books.py` and the **`read_book`** tool, offered once Studio has put a book in `books/` (chapters of short
passages as JSON) and the built-in voice is used. The text goes straight to the voice (`read_aloud` in a
`response.create`'s metadata, see `voice_bridge.py`), never through the AI, so it is read word for word. Between
passages Reachy listens; pushing an antenna stops it. Bookmarks are kept in `books/bookmarks.json`.

## Cooking, games and language practice

`activities.py` and the **`activity`** tool (`REACHY_MINI_ACTIVITIES=true`, off by default): cooking a recipe step
by step, trivia, twenty questions, rock paper scissors, practising a language. The AI gets the rules of an activity
only when it starts. The app keeps the steps, the score and the secret word, and picks rock, paper or scissors, all in
memory only. During a game Reachy doesn't bring up things of its own, and with name mode on there are 45 seconds to
answer without its name.

## Answer when it hears its name

Off by default (`name_mode.py`). When on, the robot hears and transcribes everything but only
answers a sentence with its name in it, or one said within a few seconds after its last reply,
so a conversation flows without repeating the name. Talk that isn't for the robot neither gets
an answer nor cuts it off mid-sentence; the person it's talking with still can.

| setting | default | |
|---|---|---|
| `REACHY_MINI_NAME_MODE` | `false` | on / off |
| `REACHY_MINI_NAME` | `Reachy` | the name; matched the way speech recognition spells it ("Richie", "Ritchie", "Reachie"…), not words that merely sound close ("reach", "ready") |
| `REACHY_MINI_NAME_FOLLOW_UP_SECONDS` | `8` | follow-up window after each reply; `0` = the name every time |
| `REACHY_MINI_NAME_LISTENER` | `true` | hear the name on the robot itself, so the antennas react at once |

**Hearing the name at once** (`name_listener.py`). The text of a sentence only comes when the sentence is over. So
the robot also listens for its name itself, in the sound: a small model of our own (2.8 MB with everything, run with
numpy, no extra packages) turns sound into speech sounds, and a scorer checks whether the sounds of the name went by.
When they do, both antennas start moving, usually within 0.2 seconds of the name and while you are still talking. Only
the antennas depend on it: whether Reachy answers is still decided from the text. It listens for the name and the
personality's other spellings, and works for any name with nothing to record or teach; `name.hearing` tells how well a
name will do ("Bo" or "Kit" are too short, Studio warns about those). Nothing is stored or sent, and in a quiet room
it does nothing at all. How the model was made, and credits, are in `scripts/name_listener`.

It uses the voice server's `create_response: false`: the server transcribes each sentence and
waits; the app asks for an answer only when it should. Sentences it doesn't answer stay in the
conversation as context.

**Ending it.** "End follow-up", "That's all", "We're done" or "Never mind", as the whole sentence (a "thanks" or the
name may be with it), closes the follow-up window at once: no answer, the antennas go still, and the next sentence
needs the name. During a game or recipe only "End follow-up" does.

**One text for all personalities.** `global_prompt.txt` in the app's folder (Studio's *Global System Prompt*)
goes before the instructions of whichever personality is active.

**Made-up "Thank you."** Speech recognition of the Whisper kind writes "Thank you." when it is given a noise. When
the whole text is one of those phrases, the sound itself is checked with the name listener's model, and the text is
dropped when nobody said it; a real "thank you" is kept.

**Other spellings.** Each personality can list other ways speech recognition writes the name
(`answers_to` in its `profile.md`, for example `answers_to = ["Zoe", "Zoee"]` for Zoey). Reachy
answers to those too, and the AI is told they are its name, so it never corrects anyone. The
sentences it didn't answer (the last 10) are listed by `name.ignored`, each with a spelling to offer
when a word sounds like the name; Studio shows them with a button to add it. Profiles with
`answers_to` need this version of the app: older ones refuse the field.

**The antennas show what Reachy is doing:** one at a time while it listens, both together as soon
as it hears its name (with the built-in voice: once the sentence is recognised) and while it works on an answer, until it
starts speaking. With name mode on, one after the other means "go on, no need for my name" and
still antennas mean "say my name".

## Checked on every change

**Fork checks** (`.github/workflows/fork-checks.yml`) start the local-first robot software in
mockup simulation and run the app with default settings for 60 s under `strace`
(`fork/ci/app_check.py`). Only local traffic passes: the robot's API, the voice server address,
the app's own page, mDNS. `--online` turns offline mode off to prove the check notices: it
catches Pollen's session server and telemetry. Audio and video are off there (CI has no WebRTC
plugin), so it covers start-up and the voice-backend connection, not a live conversation.

**What the app keeps** is checked too (`fork/ci/kept_data.py`): every data file the code names is
listed in `fork/ci/kept_data.txt` with what it holds. If an update from Pollen adds a new one, such
as the conversation memory being worked on, the check fails until someone has looked at it. That
memory keeps transcripts and has another AI service summarise them, so offline mode never offers
its tools and gives it no service to use.

Run it yourself (Linux, `sudo apt install strace`):

```
uv sync
uv pip install "reachy-mini[mujoco] @ git+https://github.com/MisterRat/reachy_mini@main"
uv run --no-sync python fork/ci/app_check.py
```

## Releases carry the wheel

Every `vX.Y.Z-local` release has the installable wheel attached
(`.github/workflows/release-wheel.yml`, built from the tag with its LFS files and refused if any
file in it is still an LFS pointer). Studio downloads it on your computer, checks GitHub's SHA-256
and installs it on the robot, so the robot needs no Git or build tools. To attach it to an older
release: Actions → *Attach the wheel to a release* → Run workflow.

## Following Pollen

The same automation as the robot fork ([its fork/README.md](https://github.com/MisterRat/reachy_mini/blob/main/fork/README.md)):

| workflow | when | what you do |
|---|---|---|
| **Sync with Pollen** (`upstream-sync.yml`) | Mondays, or *Run workflow* | PR *Update from Pollen*: green → **Merge** |
| **Follow Pollen's releases** (`pollen-release.yml`) | daily | nothing: Pollen's `vX.Y.Z` becomes `vX.Y.Z-local` once every check passes, and Studio is told |
| **Fork checks** (`fork-checks.yml`) | every PR, push and release | nothing, unless one goes red |

Conflicts push nothing. The weekly sync notes them on its run's page; for a Pollen release the run fails.

**One-time setup:** the `SYNC_TOKEN` token from the robot fork's setup also needs this
repository: GitHub → Settings → Developer settings → Fine-grained tokens → *Reachy fork sync* →
**Repository access** → add `reachy_mini_conversation_app` → **Update**. Then add the same token as
the secret `SYNC_TOKEN` here (Settings → Secrets and variables → Actions).

Pollen's *Sync PR Preview to Hugging Face Space* workflow publishes to Pollen's Hugging Face Space and
always fails in a fork: disable it in **Actions** → *⋯* → **Disable workflow**.
