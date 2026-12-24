# Changes

## vB7

vB7 is built on vB6. The aim is speed. Files written with vB6 open as they are. With the default settings and English conversations, the messages found in a window below 6k are the same as with vB6; for other languages see [Languages](#languages). In a wider window, search is done with a short vector, so it can differ a little; `vector_by_window = 768` searches as vB6 does.

### Model and device

- **32 bit is back.** The `gemma_bits` setting is 8 (default) or 32; you choose. 32 bit files that vB6 did not open are [opened again](TROUBLESHOOTING.md#opening-old-files). `reindex` converts in both directions.
- **Mac GPU (MLX).** `mlx` was added to the `device` setting; `auto` runs a 32 bit memory on the Mac GPU if MLX is installed. At 8 bit, MLX returns memories that differ a little from the CPU's. Details: [Usage](USAGE.md#mac-gpu-mlx).
- **Shorter vector.** New `vector_size` setting: 768 (default), 512, 256, 128. Going from longer to shorter, `reindex` does not run the model again on the texts.
- **Vector length by window.** New `vector_by_window` setting chooses, according to the window, how many numbers are used in search. Default: 768 for windows below 6k, 256 at 6k and above. The file does not change. Details: [Usage](USAGE.md#shorter-vector).

### Languages

Details: [Languages](LANGUAGES.md).

- **Keyword search works in every script**, including those written without spaces.
- **Memory budgets** count characters of other scripts for more, so packs in those scripts stay near the budget and hold fewer messages than before.
- **Dates** are read in the languages the Unicode CLDR has data for, not only English. Date notes (`resolve_dates`, on by default) therefore appear in other languages too.
- **Questions about files** in other languages are recognised by meaning. Text files that are not UTF-8 are read in the code page they look most like. OCR warns about some text it cannot read.
- The rules that vB6 had for one language besides English are gone. Connectors in `date_search`, `updates`, question wording and stop-word lists are now English only, and notes and labels written into a pack are in English.
- **Word index.** A memory file with text in such scripts gets the new word index when it is opened. An older version can still open it; what it adds is indexed again at the next open by vB7.

### Changed names

Code that reads these must be changed:

| Where | Before | Now |
|---|---|---|
| `last_route()` keys | `neden`, `elenenler`, `özellikler`, `yönlendirme_ms` | `reason`, `rejected`, `features`, `route_ms` |
| Preset information keys | `amac`, `pencere` | `purpose`, `window` |
| Automatic-selection rule names and the source names of RAM and time figures | Turkish | English |
| Confirmation in the model commands | also `e`, `evet` | only `y`, `yes` |

File headers in a pack read `[file NAME, page 2 @ DATE]`.

### Speed and memory

- `ram_links`: the links between messages take less RAM, and can be not kept at all if wanted. On by default.
- `parallel_recall`: other search work is done while the question's embedding is being computed. On by default.
- The access record became much smaller: for each question, a single record is written instead of one line per message. The history is not trimmed. The thread that wrote records in the background has been removed.
- Old access lines stay where they are and are read. What happens when you open with vB6 is on the [Troubleshooting](TROUBLESHOOTING.md#opening-a-file-used-with-vb7-in-vb6) page.

### Fix

- When a link is in use and another link in the same process deletes or corrects something, the removed text could stay in RAM of the first link, in a narrow range, until its next operation or until `close()` was called. Now it is released when the current use ends. This bug was also in vB6.

### Entry point

- `from archive.vb7 import Archive, reindex` and `python -m archive.vb7`. `archive.vb6` has been removed; change the imports and commands.
- The version of the compiled part has changed; if you built it yourself, [build it again](INSTALL.md#compiled-part).

## vB6

vB6 is built on vB5.1. The aim is simplicity and speed. The points below describe the state in vB6.

### Model

- The only embedding model is **EmbeddingGemma**. `potion`, `potion-2m`, `potion-8m`, `potion-32m` and `model2vec` were removed. `hashing` is for tests only.
- Gemma works only at **8 bit**; the model comes with the package. Old gemma files written with 32 bit (most files from before vB6) could not be opened and had to be converted with `reindex`. Conversion did not need the 32 bit model (vB7 opens these files again).
- The licence texts are in the model folder.

### Search

- BM25 was removed. The keyword score is tf-idf balanced by length (the score used in vB5.1 when `word_score` was off).
- The learned ranker, the vB2 base and the second index (`cascade`) were removed.
- The `no_match` thresholds are also used for the 8 bit model.

### Speed

- For a memory in a file, scoring and ranking can be done with Rust; the results are the same as on the Python path.
- The access record is written later, in the background.
- The default of `warm_start` became `background`.

### Settings

| Setting | vB5.1 | vB6 |
|---|---|---|
| `embedder` | potion | gemma |
| `gemma_bits` | 32 | setting removed, always 8 |
| `warm_start` | off | background |

- Removed settings: `base`, `word_score`, `word_score_k1`, `word_score_b`, `bm25`, `bm25_k1`, `bm25_b`, `text_rank`, `learned_ranker`, `second_embedder`, `potion_loader`, `autopreset_max_heavy`, `gemma_bits`. If given, an error is raised.
- Removed presets: `potion`, `locomo`, `vb2`, `nano`, `micro`, `small`, `medium`, `fast`, `longmemeval`, `assistant_chat`.
- `autopreset` is now `off` or `rules`. The user–assistant rule was removed.

### Entry points

- The entry point of vB6 was `archive.vb6`.
- `archive.vb2`, `vb3`, `vb3_potion`, `vb3_gemma`, `vb41`, `vb41_cli`, `vb43` and `vb5` were removed; `python -m archive.vb42` does not work as a command.

### Files

- The keyword score of file parts became tf-idf. For questions asked with general words (such as "file"), fewer extra files may come back.

## What had been fixed in vB5

vB5 did not add a new family of features; it fixed the faults in vB4.3.

### Deleting and correcting

| Problem | Now |
|---|---|
| In a `forget` call, when `file` and `user` were given together, all of that user's data was deleted | Only the named file is deleted |
| When only `file` was given with `dry_run=True`, the file was still deleted | Nothing is deleted; what would be deleted is counted |
| When `ids` was given as a single text, it was read letter by letter and the requested message was not deleted | It is counted as a single ID |
| `edit` did not always return all the IDs of the corrected message | It returns the IDs of the message (and its parts) |

### Recording and files

| Problem | Now |
|---|---|
| A memory file whose path contained `#`, `?` or `%` could fail to reopen | These characters no longer cause a problem |
| A `reindex` that was interrupted left the new file behind, and the same name could not be tried again | The files created by that attempt are removed; the old file is not touched |
| When leaving the vB2 base with `reindex`, the end of long messages was left out of search | Long messages are kept by splitting them into parts |
| A message in the form `{"role": ..., "content": ...}` was recorded without an error, using the key names as values | It is read correctly; only messages from tool calls are skipped, and a marker is put in place of images, audio and files. An unrecognised form raises `ValueError` |

### Search and text

| Problem | Now |
|---|---|
| With a very long question, no messages could come back, or an error was raised | Some messages still come back |
| `load` ignored the `date_search` setting | It takes it into account |
| Adding the `no_match` note could make the text exceed the budget | Room is made for the note (when no file parts are added to the answer) |
| In a window slightly above the 16k or 64k limit, messages got less room than at the limit | As the window grows, the room left for messages does not shrink |
| Messages from different sessions of the same day were interleaved | Each session stays together |
| For a memory in a file with `word_score` off, the keyword score also counted other users' messages; `prf` also gave a different weight than in a memory in RAM | Only that user's messages are counted |
| For the main question, keyword search was done twice in one search | It is done once |
| A line inside a message that looked like a heading could appear to be a real heading | Such lines get `> ` at their start |
| `mem.system.tools.call` did not take the lock used by the other operations | It uses the same lock |

### Dates

| Problem | Now |
|---|---|
| Compound numbers such as "twenty five", "yirmi beş" and "two hundred" were not read in full | They are read in full |
| A wrong date could come from part of a partial expression such as "2-3 weeks ago" or "half a year ago" | No date is written for such expressions |
| A date was guessed for days without a year ("May 3") and for vague expressions such as "a few weeks ago" | No date is guessed; such expressions are kept as they are |
| The last messages of a session that started late at night could be counted as the next day | They stay on the session's day |
