# Presets

A preset is a set of keys chosen together for a particular job.

```python
from archive.vb7 import Archive

mem = Archive.open("preset.sqlite3", config="temporal")
mem.close()
```

| Name | What for | Index |
|---|---|---|
| `gemma` | Default settings. | gemma |
| `compact` | Default + compact pack. | gemma |
| `precise` | Compact pack + light reranker. Needs a reranker model. | gemma |
| `max_recall` | Retrieve as much evidence as possible in a narrow window. Same as gemma. | gemma |
| `max_recall_16k` | 16k and larger window. Speaker priority off. | gemma |
| `group_chat` | Short-message chat between named people. Same as gemma. | gemma |
| `temporal` | Time questions. Date resolution and time order on, speaker priority off. | gemma |
| `multi_evidence` | Questions whose answer is spread over several messages. Same as gemma. | gemma |
| `inference` | Questions that need a conclusion drawn from what is found. Same as gemma. | gemma |
| `documents` | Default + PDF, Word, TXT and MD files. | gemma |
| `multimodal` | Default + all file types. Needs the OCR, speech and photo models. | gemma |

Some names lead to the same settings. The purpose is that you can choose by writing the name of the job. You can also see the list with a command:

```bash
python -m archive.vb7 presets
```

## Two ready-made recipes

```python
# Narrow window: 4k–8k
narrow = Archive.open("recipe.sqlite3", window=4096, config={"preset": "compact"})
narrow.close()

# Wide window: 16k–32k
wide = Archive.open("recipe.sqlite3", window=16384, config={"preset": "max_recall_16k"})
wide.close()
```

| Layer | Narrow window | Wide window |
|---|---|---|
| Purpose | Fit many messages into little space | Simple selection in a large window |
| Compact pack | On | Off |
| Speaker priority | On | Off |

- **Give the settings every time you open.** Only the recording settings are saved in the file. If you open without `config`, you get no error, but the choices in the instant class return to their defaults.
- `window` is not saved in the file and is not set by `config`; if it is not given, it is 8192.
- The two recipes have the same recording settings; the same file can be opened with both without `reindex`.

## How to choose?

1. **Data:** `group_chat` for chats between named people.
2. **Question type:** if the questions are always of the same type, `temporal`, `multi_evidence` or `inference`.
3. **Window:** `compact` if it is narrow, `max_recall_16k` if it is wide.
4. If you are not sure, start with the default (`gemma`).

To leave the choice to the program: [Auto-selection](AUTO-SELECTION.md). A preset is a starting suggestion; compare it on your own data with a few questions.

## Switching

Presets use the same model (EmbeddingGemma, context index off) and do not interfere with the choice of `gemma_bits`, `vector_size` and `vector_by_window`. So to switch between them it is enough to reopen the memory with the new settings. With a file written with `context_index = "prev"`, a preset that states a `context_index` value raises `IndexMismatch`.

## Using a preset with changes

```python
mem = Archive.open("preset.sqlite3", config="temporal", window=4096, prf=True)
mem.close()
```

The same in the settings file:

```toml
preset = "temporal"
prf = true
```
