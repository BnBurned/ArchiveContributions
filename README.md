# vB7

**Author:** Yiğit Yanık (bnBurned)

vB7 is a memory library for AI agents. It stores past conversations; when a new question arrives, it finds the messages that are needed and gives them as a text that fits into the model's context window. "Archive" is the team's name; the Python package and the main class carry this name too.

> **What is this version?**
>
> | | |
> |---|---|
> | **Model** | EmbeddingGemma, 8 bit (ships with the package). Optional 32 bit and rerankers |
> | **Used for** | Assistant, group chat, multi-user server |
> | **Difference from the previous version** | Work outside the model is faster, the 32 bit option is back, a Mac GPU (MLX) and a shorter vector option. Details: [Changes](docs/CHANGES.md) |
> | **System tested** | macOS on Apple silicon (arm64) only. Linux, Windows and NVIDIA GPUs were not tested |
>
> **Licence:** All rights reserved; no use without permission. See [LICENSE](LICENSE).

Recording and searching do not call a language model. Everything runs on your own computer. The data is kept in a single SQLite file, or only in memory.

## What is it for?

Language models cannot see conversations that do not fit in their window. vB7 keeps the whole history and, for every question, brings only the relevant part to the front.

- An assistant that remembers a user even weeks later
- An answer to "who said this, and when?" in a group chat
- An agent that remembers earlier decisions in long-running work

vB7 does not write the answer itself. It prepares the evidence text to give to the model; the model you use writes the answer.

## Quick start

Python 3.11 or newer is required. In the package folder (for Windows, see [Install](docs/INSTALL.md)):

```bash
python3 -m venv env
env/bin/pip install -e ".[embed]"
env/bin/python example.py
```

The 8 bit model that ships with the package is used; no download is needed. If you got the repository with `git clone`, the model and the compiled part are not in the repository: [Install](docs/INSTALL.md#installing-from-a-git-repository).

```python
from archive.vb7 import Archive

mem = Archive.open("memory.sqlite3", window=8192)
mem.add_session("2023-05-08", [
    ("Ada", "I finally adopted a cat yesterday!"),
    ("Can", "That's great, what is the name?"),
    ("Ada", "Pamuk. She is white and very shy."),
])
print(mem.recall("What is the name of Ada's cat?"))
mem.close()
```

`recall` returns a text. Give this text to your model before the question.

## What can it do?

| Feature | In short |
|---|---|
| Recall | Finds the evidence for a question and fits it into the window |
| Adding to an open chat | Records message by message while the session is running |
| Safe recording | Even if the program crashes, no half-written session is left |
| Simultaneous use | Several threads and programs can use the same memory |
| Deleting and correcting | Permanently deletes a message, a session or a user |
| User separation | Memories in one file that do not get mixed up |
| Speed options | CPU, NVIDIA GPU or Mac GPU (MLX); 8 or 32 bit; shorter vector |
| On/off settings | Each feature separately; together with presets |
| Files | PDF, Word, TXT, MD, text in pictures, audio recordings, photos and music; each is enabled separately |
| "I don't know" warning | Reports when the answer may not be in the memory |
| Search by date | "What did we talk about last week?" looks only at that week |
| Up-to-date marker | Marks the old value of information that changes, such as an address or phone number |
| Automatic selection (experimental) | A preset chosen according to the question |

## Two ready-made recipes

| Recipe | Window | To be given to `Archive.open` |
|---|---|---|
| Narrow window | 4k–8k | `config={"preset": "compact"}` |
| Wide window | 16k–32k | `config={"preset": "max_recall_16k"}` |

Give the window size separately with `window`, and write the same settings every time the file is opened. Details: [Presets](docs/PRESETS.md#two-ready-made-recipes).

## Documents

| Document | Contents |
|---|---|
| [Changes](docs/CHANGES.md) | What changed in vB7 |
| [Install](docs/INSTALL.md) | macOS, Linux, Windows; models; compiled part |
| [Usage](docs/USAGE.md) | Saving, searching, connecting to a model, command line |
| [How it works](docs/HOW-IT-WORKS.md) | The layers and the path a question follows |
| [Settings](docs/SETTINGS.md) | All keys |
| [Files](docs/FILES.md) | Adding documents, pictures, audio and music |
| [Languages](docs/LANGUAGES.md) | What works in every language, what is read in many, what is English only |
| [Auto-selection](docs/AUTO-SELECTION.md) | Preset selection per question, banning, resource limits |
| [Presets](docs/PRESETS.md) | Which preset for which job |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | Error messages, old files, limits |
| [Developer guide](docs/DEVELOPER.md) | Folders, tests, adding a new feature |

## Model licence

EmbeddingGemma is subject to Google's [Gemma terms of use](https://gemma.ai/resources/terms) and [prohibited use policy](https://gemma.ai/resources/prohibited-use/). The 8 bit model in the package is a modified version. The texts are inside the model folder: `models/gemma-8/NOTICE.txt`, `models/gemma-8/GEMMA_TERMS.txt`, `models/gemma-8/GEMMA_PROHIBITED_USE_POLICY.txt`.

## Date data licence

The words used to read dates in languages other than English come from the Unicode CLDR, under the [Unicode License v3](archive/licenses/UNICODE_LICENSE.txt).

## Origin and licence

**Author:** Yiğit Yanık (bnBurned)

The base is the [BL4z3es/Archive](https://github.com/BL4z3es/Archive/tree/2204a) project. **All rights reserved.** All rights belong to bnBurned (Yiğit Yanık). It may not be used, copied, changed, sold or distributed for any purpose, including personal use, without written permission from the copyright holder. Details: [LICENSE](LICENSE). Third-party libraries and models are subject to their own licences.
