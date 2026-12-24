# Troubleshooting

## Error messages

All setting errors are of the `SettingError` type; `IndexMismatch` is included in it.

| Message | Meaning | Solution |
|---|---|---|
| `unknown switch ...` | The setting name is wrong | Look at the similar names in the message or the [Settings](SETTINGS.md) page |
| `... is outside [...]` | The value is outside the permitted range | Give a value inside the range |
| `these settings no longer exist in vB7, delete them: ...` | A removed setting was given | [Removed settings](#removed-settings) |
| `preset '...' no longer exists in vB7` | A removed preset | Choose one from the [Presets](PRESETS.md) list |
| `embedder '...' no longer exists in vB7` | A removed model | Delete the setting |
| `... was indexed with ...` (`IndexMismatch`) | The file was written with another recording setting | Open it without giving that setting, or build a new file with `reindex` |
| `... was made with ..., which vB7 no longer has` | An old file | [Opening old files](#opening-old-files) |
| `... was not written by AIOMemory` | The file is not a memory file of this library | Record the conversations in a new file |
| `reindex: ... already exists` | The new file name is in use | Give another name |
| `... is not on this machine` | The model file is missing | [Model not found](#model-not-found) |
| `checksum mismatch`, `incomplete` | The downloaded file is corrupt or partial | Run the command again; a corrupt file is not left behind |
| `vector_size=... works only with embedder='gemma' ...` | A short vector works only with Gemma | Leave `vector_size` at 768 |
| `... no step from window 0 ...`, `... a whole number from ...` | The window limit or number is invalid | Limits are written like `"0"`, `"6k"`, `"16384"`, and `"0"` is required; numbers are whole numbers between 128 and 768 |
| `... was indexed with 32 bit gemma, which cannot be loaded` | The 32 bit model is missing | [32 bit and 8 bit](#32-bit-and-8-bit) |
| `device='mlx': ..., using the CPU` (warning) | MLX is not usable | Look at the reason in the message; `pip install -e ".[embed,mlx]"` |
| `gemma embedder needs the optional extra` | The libraries are not installed | `pip install -e ".[embed]"` |
| `reranker='light' needs ...` and similar | The reranker model is missing | Run the download command in the message |
| `LockTimeout` | The memory has been locked for a long time by another thread or program | Wait, or increase the `lock_timeout` value |
| `schema_version ... is newer than ...` | The file was written with a newer version | Open it with that version |
| `no_match has no measured threshold` | There is no warning threshold for this model | Turn off the `no_match` setting |
| `a turn is (speaker, text) or ...` | The message is not in a recognised format | [Usage](USAGE.md#messages-in-role-and-content-format) |
| `dry_run is for text_match ...` | `dry_run` was given only with `sid`, `ids` or `user` | Use `text_match`, or look with `--dry-run` on the command line |
| `files is off` | File support is off | Turn it on with `config="documents"` or `"multimodal"` |

The errors of automatic selection are described on [their own page](AUTO-SELECTION.md#errors).

## Removed settings

vB7 does not skip a removed setting silently. Delete the lines named in the message from your settings file or your code. The list is on the [Settings](SETTINGS.md#removed-settings) page. Nothing has to be written in place of `word_score` and `bm25`: the keyword score now has a single form (tf-idf). Write `"rules"` or `"off"` in place of `autopreset = "cascade"`.

A `.toml` file written by the `init` command of an older version contains these lines. The easiest way is to produce a new one and carry your own changes over to it:

```bash
python -m archive.vb7 init new-settings.toml
```

## Opening old files

First take a backup of the file.

| Old file | In vB7 |
|---|---|
| Written with 8 bit gemma (including vB6 files) | Opens as it is |
| Written with 32 bit gemma (recorded precision 32, or none recorded; most gemma files from before vB6) | Opens as 32 bit; the 32 bit model is needed |
| Written with `potion` or another removed model | `IndexMismatch`; must be converted |
| Written with the vB2 base (`base="vB2"`) or with a second index | `IndexMismatch`; must be converted |
| Written with `hashing` | Opens without a warning, but does no meaning search; convert with `--set embedder=gemma` |

The conversion command (the error message gives the same one):

```bash
python -m archive.vb7 reindex old.sqlite3 new.sqlite3
```

In Python:

```python
from archive.vb7 import reindex

reindex("old.sqlite3", "new2.sqlite3").close()
```

- The recorded sessions of all users (with their dates and message numbers) and the added files are carried over. Deleted messages stay deleted.
- **A file whose main model is `hashing`** (for example one written with the old `nano` setting, or one with a second index) stays `hashing` after a plain `reindex`, and does no meaning search. For such a file with a second index, the error message writes the command with `--set embedder=gemma`; add it yourself:

```bash
python -m archive.vb7 reindex old.sqlite3 new-gemma.sqlite3 --set embedder=gemma
```

- The old model is not loaded, and the old file is not written to.
- The precision of a `gemma` file is kept. To convert to 8 bit, give `--set gemma_bits=8`.
- The originals of added files are read from the `<old file>.files` folder; if they are elsewhere, give `--files-dir`.
- `context_index` and `split_long_turns` are kept (they are not kept for vB2 files). Settings in the instant class are not stored in the file; give them again.
- In a vB2 file, if a session has no valid date, the conversion stops with an error.
- The second index file (`.second.sqlite3`) is not used; the new memory is built from the main file.

A file that holds text in scripts such as Chinese, Thai or Arabic also gets a new word index when it is opened; nothing has to be done ([Languages](LANGUAGES.md)).

## 32 bit and 8 bit

A Gemma file is opened with the precision it was written with; old files with no recorded value are 32 bit.

- `... was indexed with gemma_bits=..., not ...`: your settings file or code has a `gemma_bits` different from the one in the file. A `.toml` file written by `init` contains the lines `gemma_bits = 8` and `vector_size = 768`; if you will use a 32 bit or short-vector file, delete these lines or write the value of the file.
- `... was indexed with vector_size=..., not ...`: the same situation, for the vector length.
- `... was indexed with 32 bit gemma, which cannot be loaded`: the 32 bit model is missing. There are two ways.

To download the model:

```bash
python -m archive.models download gemma
```

Or convert the file to 8 bit (the 32 bit model is not needed):

```bash
python -m archive.vb7 reindex old.sqlite3 new8.sqlite3 --set gemma_bits=8
```

A `reindex` done without `gemma_bits` leaves the file at 32 bit and needs the 32 bit model.

## Opening a file used with vB7 in vB6

- A file with 8 bit and `vector_size = 768` opens, and the memory's content works the same. vB6 does not open a 32 bit or short-vector file.
- vB6 does not see vB7's access record tables: the access history written by vB7 does not appear there, and vB6 writes its own records to the old table.
- Messages you delete with vB6 leave vB7's access index at once. Records not yet indexed keep only the message IDs; they are cleaned up when vB7 opens the file again or updates the index. If vB6 adds the same ID again in the meantime, a few old access times may appear on the new message.

- An older version that opens the file again reads it; what it adds gets the new word index at the next open by vB7.

## Model not found

- **8 bit model:** it must be in the `models/gemma-8/` folder of the package. If you got the package with `git clone`, it is not there; see [Install](INSTALL.md#installing-from-a-git-repository). If you installed without `-e`, reinstall with `pip install -e ".[embed]"`, or point to the folder with `ARCHIVE_MODEL_GEMMA_8_DIR`.
- For a `git clone` install, to produce the 8 bit model, first run `python -m archive.models download gemma`, then `python -m archive.models quantize gemma`.
- **32 bit model:** `python -m archive.models download gemma`.
- To see where everything is:

```bash
python -m archive.models status
```

If the `ARCHIVE_MODEL_..._DIR` variable points to a wrong folder, the search does not look anywhere else; correct the variable or delete it.

## Compiled part not used

```bash
python -m archive.native
```

If it prints `not used`, the memory still works and gives the same results, only more slowly. Possible reasons:

- There is no ready-made binary for this system (the ready-made one is only for macOS arm64), or the repository was obtained with `git clone`.
- `ARCHIVE_NATIVE=0` has been given.
- The zip file was downloaded with a browser, and macOS refused to load the unsigned binary. This case has not been tried.

The solution is to install Rust and build it yourself:

```bash
python -m archive.native build
```

## Common issues

**The message I expect does not come back.** Try in turn: make the window larger, check that the names in the question are the same as the names in the record, and remove any extra lines you added to the question.

**The 32 bit memory is slow.** On a computer without a GPU, 32 bit is noticeably slow. Convert to 8 bit with `reindex`; installing MLX on the Mac is another option.

**On the same Mac, different memories come back when the device changes.** At 8 bit, the CPU and MLX vectors differ a little. If you want the CPU's results, give `device = "cpu"`.

**The first question is slow.** The model and the caches are loaded into memory at first use. `warm_start` does this in the background; the value `"on"` does it inside `open`.

**The retrieved text seems larger than the budget.** The token count is an estimate, and there is no setting for your model's own tokenizer. If your model's counter gives a higher number, make the `window` value smaller. Some scripts and tokenizers differ more than others ([Languages](LANGUAGES.md#limits)).

**Fewer messages come back in a language written in another script.** Its characters are counted for more, so that the budget is kept.

**A warning says the text encoding was guessed.** The file is not UTF-8. Check the text; if it is wrong, save the file as UTF-8 and add it again.

**A warning says some text in a picture could not be read.** OCR reads Latin letters only. The warnings of a file are in `mem.file_status(id)["warnings"]`.

**Dates are calculated wrongly.** Check the date given to `add_session`; relative expressions are resolved from it.

**My setting disappeared when I reopened.** Changes made with `set` are not written to the file. Use a `.toml` file.

**The program was forcibly ended.** Sessions that were completed remain; access records that were not yet written may be lost.

**The power failed or the operating system crashed.** The file stays consistent, but the most recently recorded sessions may be missing; check the last ones you added.

## Limits

- vB7 finds the original messages. It does not write answers, does not produce summaries, and does not resolve contradictions between two messages.
- Deletion does not cover backups of the file, or text that was already sent to the model.
- The IDs are removed from access records of deleted messages, but the record line of a question (time, reason, task ID) may remain even if all its messages are deleted: records not yet indexed and left with no messages are deleted, while the lines of indexed ones remain. The rest are deleted with a `forget` given with `user` alone.
- User separation is not access control; the authentication must be done by your application.
- The memory file is not encrypted and contains the original conversations. Protect access to the file yourself.
- Not every way of writing a date is read; then only the message date appears. Some features know only English ([Languages](LANGUAGES.md)).
- No time guarantee is given. It should not be used in real-time control tasks.
- Tried only on macOS arm64. Linux, Windows and NVIDIA GPUs have not been tried.
