# The name listener's sound model

`src/reachy_mini_conversation_app/bundled/name_listener` holds three files the robot uses. They were made once with the
two programs here; nobody who uses the robot runs these.

| File | What it is |
|---|---|
| `model.npz` | the sound model: 1.9 million numbers, one byte each |
| `sounds.xz` | how about 175,000 English words are said |
| `talk.npz` | how ordinary talk runs from sound to sound, to work out how strict to be with a name |

1. `train.py` teaches the model. It downloads LibriSpeech (about 30 GB) next to itself and needs an NVIDIA graphics
   card. The second and later runs also need a first model in `result/model.npz`, used only to find where each word is.
2. `build_assets.py` packs the result into the three files.

## Credits

- **LibriSpeech** (`train-clean-100` and `train-clean-360`), by Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev
  Khudanpur, from LibriVox recordings: <https://www.openslr.org/12>, licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Used to teach the model; no recordings are included.
- **LibriSpeech lexicon**: <https://www.openslr.org/11>, public domain. The word list, with letters matched to sounds,
  is made from it.
- The two short recordings in `tests/name_listener_sound.npz` are computer-made with Kokoro (Apache 2.0).
