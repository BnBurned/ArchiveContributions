# Settings

This page describes all the settings of vB7. The same settings, with their descriptions, are also in the [vb3_aio.toml](../archive/vb3_aio.toml) file.

## How to give a setting?

```python
from archive.vb7 import Archive

mem = Archive.open("settings.sqlite3", speaker_prior=False)   # one by one, when opening
mem.set(decompose=True)                                        # on an open memory
print(mem.settings()["decompose"])
mem.close()
```

There are three ways, and the later one overrides the earlier one: the defaults, `config` (a preset name, a `.toml` file or a dictionary), and the keys given one by one.

```bash
python -m archive.vb7 init settings.toml
```

```bash
python -m archive.vb7 show --config settings.toml --set speaker_prior=false
```

A change made with `set` is not written to the file; when you reopen the memory, give it again.

## Two classes

- **instant:** changes at once in a memory that is already stored.
- **reindex:** applied when messages are recorded and stored in the memory file. Giving a value different from the one in the file raises an `IndexMismatch` error. To change it, a new file is built with `reindex` ([Usage](USAGE.md#reindexing)).

## Environment variables

These are not written to the settings file.

| Variable | What it does |
|---|---|
| `ARCHIVE_NATIVE=0` | Turns off the compiled (Rust) part. The result does not change, only the speed |
| `ARCHIVE_MODELS_DIR` | The folder of downloaded and built models |
| `ARCHIVE_MODEL_GEMMA_8_DIR` | The 8 bit gemma folder |
| `ARCHIVE_MODEL_GEMMA_DIR` | The 32 bit gemma folder (for `gemma_bits = 32` and the `quantize` command) |
| `ARCHIVE_RERANKER_TINY_DIR`, `ARCHIVE_RERANKER_LIGHT_DIR`, `ARCHIVE_RERANKER_HEAVY_DIR` | Reranker model folders |
| `ARCHIVE_CALIBRATION` | Path of the measurement file for automatic selection |

## Removed settings

These settings do not exist in vB7: `base`, `word_score`, `word_score_k1`, `word_score_b`, `bm25`, `bm25_k1`, `bm25_b`, `text_rank`, `learned_ranker`, `second_embedder`, `potion_loader`, `autopreset_max_heavy`. If one of them is given in a dictionary, in the settings file or in a `set` call, it is not skipped silently: an error is raised. The solution is on the [Troubleshooting](TROUBLESHOOTING.md#removed-settings) page.

## Storage

### `embedder`

The model that turns messages and the question into a sequence of numbers (embedding). gemma: EmbeddingGemma; multilingual, looks at the whole sentence. hashing: for tests only; it uses no model and does not understand meaning.

- **Valid values:** "gemma", "hashing"
- **Default:** `"gemma"`
- **When to change:** In a real memory, always gemma.
- **Side effect:** Written to the file; opening it with another value raises IndexMismatch. A file written with hashing opens without a warning but does no meaning search.
- **Class:** reindex

### `context_index`

prev: the first 25 words of the previous message (less for a long text in a language without spaces) are added to the search text of each message. The text shown to the model does not change.

- **Valid values:** "off", "prev"
- **Default:** `"off"`
- **When to change:** Can be tried in conversations with many short answers that make no sense alone, such as "Yes, exactly".
- **Side effect:** Written to the file. With prev, deleting or editing a message also updates the search text of the next message. The no_match threshold is chosen according to this setting.
- **Class:** reindex

### `split_long_turns`

Splits a message longer than 1500 characters into consecutive parts (#p2, #p3...). When off, everything after the 1500th character is dropped for search and display.

- **Valid values:** true, false
- **Default:** `true`
- **When to change:** Keep it on if there are long assistant answers.
- **Side effect:** Written to the file. When off, a part that is cut off cannot be searched; to turn it on later, a reindex is needed.
- **Class:** reindex

### `gemma_bits`

How many bits of the Gemma model are used. You choose it; it does not change by itself. 8: ships with the package, faster on the CPU, needs less RAM. 32: downloaded separately (python -m archive.models download gemma). The two produce slightly different vectors. Old files with no saved value are 32 bit and open as such.

- **Valid values:** 32, 8
- **Default:** `8`
- **When to change:** Keep 8. Choose 32 to use a file written with 32 bit as it is, or if you want the 32 bit results.
- **Side effect:** Written to the file; opening it with another value raises IndexMismatch. The size of the memory file does not change. A 32 bit memory taken to a computer without a GPU is noticeably slow there. hashing does not use this setting.
- **Class:** reindex

### `vector_size`

How many numbers of the Gemma vector are stored in the file. 768 is the full vector; the others take that many numbers from the start and rescale them. vector_by_window decides how many numbers are used in search; a longer one than stored cannot be used. Files with no saved value are 768.

- **Valid values:** 768, 512, 256, 128
- **Default:** `768`
- **When to change:** Keep 768: for a faster search in very large memories, shorten with vector_by_window, which can be undone. If you also want the file smaller, choose 256; that file is searched with at most 256 numbers in every window.
- **Side effect:** Written to the file; opening it with another value raises IndexMismatch. Finding the right message may get worse, most of all in small windows and short sizes. Files shrink at 256 and 128, not at 512. The text of files added at 128 may not come up in questions. Only while embedder = "gemma".
- **Class:** reindex

### `vector_by_window`

How many numbers of the Gemma vector are used in search, according to the context window. Each pair means "from this window on, this many numbers". Default: 768, the full vector, in every window. You can write as many limits as you like; the "0" limit is required. A single number means the same for every window. The model was trained for 768, 512, 256 and 128; these are the recommended values. The vectors in the file do not change; the shortening is done in RAM.

- **Valid values:** window limits and integer pairs between 128 and 768, or a single number
- **Default:** `{"0" = 768}`
- **When to change:** Keep the default unless the memory is very large and search time or RAM matters more than finding every message. Then shorten in the wide windows, for example {"0" = 768, "16k" = 256}. Do not shorten in windows below 6k: in a small window more correct messages are missed.
- **Side effect:** Takes effect at once. Messages found with a short vector may differ a little from those found with the full vector. When the window moves to a step with another length, the first question after that takes longer, because the vectors are prepared again. 128 may miss the text of added files. Only while embedder = "gemma".
- **Class:** instant

## Ranking

### `speaker_prior`

If exactly one speaker's name appears in the question, adds a score to that speaker's messages and takes some away from the others. If there is no name, or more than one, it does nothing.

- **Valid values:** true, false
- **Default:** `true`
- **When to change:** In chats with named people. It does not apply when the roles are only user/assistant.
- **Side effect:** The ranking changes. When off, speaker_bonus and speaker_penalty are not used.
- **Class:** instant

### `speaker_bonus`

The score added to the messages of the speaker named in the question.

- **Valid values:** 0.0 – 5.0
- **Default:** `0.2`
- **When to change:** Has an effect when speaker_prior is on.
- **Side effect:** A large value can also bring up unrelated messages of the named person.
- **Class:** instant

### `speaker_penalty`

The score taken away from the messages of the other speakers.

- **Valid values:** 0.0 – 5.0
- **Default:** `0.1`
- **When to change:** Has an effect when speaker_prior is on.
- **Side effect:** A large value pushes the answer back if it is in another person's message.
- **Class:** instant

## Reranker

### `reranker`

Re-ranks the first candidates with a separate model that reads them together with the question (cross-encoder). tiny: a very small TinyBERT. light: a small MiniLM, few candidates. heavy: bge-reranker-base, larger and clearly slower. true: your own model given with reranker_model.

- **Valid values:** "off", "tiny", "light", "heavy" (or true / false)
- **Default:** `"off"`
- **When to change:** When time does not matter and the window is tight. If all candidates fit anyway, changing the order does not change the selection.
- **Side effect:** Every question becomes slower, and a separate model is loaded into memory. If the model is missing, an error is raised; it does not switch to another level.
- **Class:** instant

### `reranker_model`

The folder of your own cross-encoder model: it must contain a single .onnx file and tokenizer.json.

- **Valid values:** folder or .onnx path
- **Default:** `""`
- **When to change:** Used when reranker = true.
- **Side effect:** You supply the model file; its licence is yours.
- **Class:** instant

### `reranker_pool`

The number of candidates given to your own model. The more there are, the longer it takes.

- **Valid values:** 2 – 500
- **Default:** `100`
- **When to change:** Used when reranker = true.
- **Side effect:** As it grows, search becomes slower.
- **Class:** instant

### `reranker_mode`

rrf: combines the old order with the model's order. pure: uses only the model's order.

- **Valid values:** "rrf", "pure"
- **Default:** `"rrf"`
- **When to change:** Used when reranker = true.
- **Side effect:** pure can push back a message that fast search had found well.
- **Class:** instant

### `reranker_tiny_model`

The model folder for tiny. If empty, the ARCHIVE_RERANKER_TINY_DIR variable is checked, then the model folder.

- **Valid values:** folder path
- **Default:** `""`
- **When to change:** Used when reranker = "tiny".
- **Side effect:** If given, only this folder is checked.
- **Class:** instant

### `reranker_tiny_pool`

The number of candidates for tiny.

- **Valid values:** 2 – 500
- **Default:** `30`
- **When to change:** Used when reranker = "tiny".
- **Side effect:** As it grows, search becomes slower.
- **Class:** instant

### `reranker_tiny_mode`

The combination method for tiny.

- **Valid values:** "rrf", "pure"
- **Default:** `"rrf"`
- **When to change:** Used when reranker = "tiny".
- **Side effect:** pure can push back a message that fast search had found well.
- **Class:** instant

### `reranker_light_model`

The model folder for light. If empty, the ARCHIVE_RERANKER_LIGHT_DIR variable is checked, then the model folder.

- **Valid values:** folder path
- **Default:** `""`
- **When to change:** Used when reranker = "light".
- **Side effect:** If given, only this folder is checked.
- **Class:** instant

### `reranker_light_pool`

The number of candidates for light.

- **Valid values:** 2 – 500
- **Default:** `30`
- **When to change:** Used when reranker = "light".
- **Side effect:** As it grows, search becomes slower.
- **Class:** instant

### `reranker_light_mode`

The combination method for light.

- **Valid values:** "rrf", "pure"
- **Default:** `"rrf"`
- **When to change:** Used when reranker = "light".
- **Side effect:** pure can push back a message that fast search had found well.
- **Class:** instant

### `reranker_heavy_model`

The model folder for heavy. If empty, the ARCHIVE_RERANKER_HEAVY_DIR variable is checked, then the model folder.

- **Valid values:** folder path
- **Default:** `""`
- **When to change:** Used when reranker = "heavy".
- **Side effect:** If given, only this folder is checked.
- **Class:** instant

### `reranker_heavy_pool`

The number of candidates for heavy.

- **Valid values:** 2 – 500
- **Default:** `40`
- **When to change:** Used when reranker = "heavy".
- **Side effect:** As it grows, search becomes slower.
- **Class:** instant

### `reranker_heavy_mode`

The combination method for heavy.

- **Valid values:** "rrf", "pure"
- **Default:** `"rrf"`
- **When to change:** Used when reranker = "heavy".
- **Side effect:** pure can push back a message that fast search had found well.
- **Class:** instant

## Packing and display

### `cost_packing`

Selects messages by their value per token: a long message must score higher to get a place. When off, only the score is considered.

- **Valid values:** true, false
- **Default:** `true`
- **When to change:** Keep it on if message lengths vary a lot.
- **Side effect:** Cannot be on together with mmr.
- **Class:** instant

### `resolve_dates`

Writes the calculated date next to words such as "yesterday": yesterday [2023-05-07]. The message's own date is always shown. No date is guessed: no date is written for expressions such as "2-3 weeks ago", "a few weeks ago", "a few days ago", or for days without a year ("May 3"). Dates are also read in other languages (docs/LANGUAGES.md).

- **Valid values:** true, false
- **Default:** `true`
- **When to change:** On if time questions matter; off if the lowest time is needed.
- **Side effect:** When on, the text gets a little longer, so slightly fewer messages fit in the window. The notes are stored when the message is recorded; a file written earlier keeps its notes until reindex. When compact_pack is on, turning this off has no effect: the compact pack writes dates in every case.
- **Class:** instant

### `time_order`

Shows the selected messages in time order; undated ones come first. When off, shows them in score order. It does not change which messages are selected.

- **Valid values:** true, false
- **Default:** `true`
- **When to change:** Keep it on if the order of events matters.
- **Side effect:** When off, compact_pack cannot be used; with stale = "order", it requires this to be off.
- **Class:** instant

### `stale`

Marks the older one of two dated messages that are very similar. order: puts the older one behind the newer one (time_order must be off). mark: adds an "older; newer version" note to the old message. No message is deleted.

- **Valid values:** "off", "order", "mark"
- **Default:** `"off"`
- **When to change:** Can be tried with information that changes (address, number, plan).
- **Side effect:** Can make it harder to answer questions about old information. Cannot be turned on together with updates and compact_pack.
- **Class:** instant

## Compact pack

### `compact_pack`

Groups the messages by session, writes the date once at the start of the session, and gives each message on one line as "Speaker: text". Repeated label and link lines are removed, and the freed space lets more messages in.

- **Valid values:** true, false
- **Default:** `false`
- **When to change:** With a narrow window or many short messages. It cannot be used while stale is on or time_order is off.
- **Side effect:** The format of the text changes; the explanation you give your model must match it. When on, resolve_dates = false has no effect.
- **Class:** instant

### `compact_refs`

In the compact pack, writes a number such as "#3" at the start of each line. The numbers also work when off; they are just not shown.

- **Valid values:** true, false
- **Default:** `false`
- **When to change:** If your model uses the memory tools. Requires compact_pack.
- **Side effect:** Each line gets a little longer.
- **Class:** instant

### `neighbour_turns`

Also adds the n messages before and after the best messages in the same session. It does not displace the best messages; it only takes the places of the lower ones.

- **Valid values:** 0 – 5
- **Default:** `0`
- **When to change:** When the question and the answer must be read together. Requires compact_pack.
- **Side effect:** Neighbours take the place of other messages with a lower score.
- **Class:** instant

### `neighbour_top`

How many messages get their neighbours looked at.

- **Valid values:** 1 – 50
- **Default:** `5`
- **When to change:** Has an effect when neighbour_turns is greater than 0.
- **Side effect:** As it grows, neighbours take up more room.
- **Class:** instant

## Candidate pool

### `graph`

From the messages found, collects new candidates from the same session and the previous/next message by walking at most two steps.

- **Valid values:** true, false
- **Default:** `true`
- **When to change:** Keep it on if the answer can be near the message found.
- **Side effect:** Turning it off can miss the answer around the message found.
- **Class:** instant

### `neighbour_expand`

Also adds as candidates the messages whose embeddings resemble the top-scoring candidates.

- **Valid values:** true, false
- **Default:** `true`
- **When to change:** When the same topic comes up in different words.
- **Side effect:** Turning it off can miss messages on the same topic written in different words.
- **Class:** instant

### `decompose`

Splits the question into parts at English conjunctions and punctuation, searches each part separately, and combines the results.

- **Valid values:** true, false
- **Default:** `false`
- **When to change:** Can be tried with questions that ask two different things at once.
- **Side effect:** The question is searched several times, search becomes a little slower, and the selection may change.
- **Class:** instant

### `prf`

Runs a second keyword search using the distinctive words in the first three messages found.

- **Valid values:** true, false
- **Default:** `false`
- **When to change:** Can be tried when the question is very short or phrased with different words.
- **Side effect:** If the first results are wrong, the second search drifts in that direction. When on, scoring is done in Python instead of Rust.
- **Class:** instant

### `relevance_floor`

If greater than zero, only messages that reach this fraction of the best score get in, and the window is not filled.

- **Valid values:** 0.0 – 1.0
- **Default:** `0.0`
- **When to change:** When the aim is to spend fewer tokens. Needed messages may also be left out.
- **Side effect:** Needed messages may be left out.
- **Class:** instant

### `mmr`

Pushes down candidates that are very similar to each other, increasing variety.

- **Valid values:** 0.0 – 1.0
- **Default:** `0.0`
- **When to change:** Can be tried with repetitive data. cost_packing must be off.
- **Side effect:** Raises an error when cost_packing is on.
- **Class:** instant

### `graph_gate`

Only for messages that come through the graph: lowers their score when their similarity to the question is low.

- **Valid values:** 0.0 – 5.0
- **Default:** `0.0`
- **When to change:** Can be tried if the graph brings unrelated neighbours.
- **Side effect:** If the answer is a message that came only through a link, it can push that message back.
- **Class:** instant

## Question-dependent behaviour

### `no_match`

Reports when the answer to the question may not be in the memory. flag: adds a note at the start of the text and still gives the messages it found. empty: gives only the note. It mostly does not catch misleading questions that confuse another person. If the note would overflow the budget, fewer messages are taken to make room for it; this is not done when file parts are also added to the answer.

- **Valid values:** "off", "flag", "empty"
- **Default:** `"off"`
- **When to change:** To reduce the model making up things that are not in the memory. The threshold has been measured for gemma and hashing; the threshold is chosen according to the vector size used in search.
- **Side effect:** The warning can also be wrong, or be missing when it is needed. The gemma thresholds were measured on English development data; 8 and 32 bit use the same thresholds.
- **Class:** instant

### `date_search`

Converts the period in the question (last week, 3 months ago, in May 2023) into a date range. boost: brings the messages of that period to the front. filter: looks only at that period. Periods are read in many languages. Words such as "since", "before", "between ... and" and "when" questions are understood in English only: a period read from another language only favours messages, as with boost, even with filter. filter does not limit the search for a question asking when something happened. recall and load also follow this setting; since and until given by the caller are a hard limit.

- **Valid values:** "off", "boost", "filter"
- **Default:** `"off"`
- **When to change:** For questions such as "What did we talk about last week?".
- **Side effect:** filter can leave out a needed message when the period is misread in a question. When on, since and until in recall can be used; for a question limited by a period, the scoring is done in Python.
- **Class:** instant

### `updates`

When a person's information about home, work, school, phone or email changes later, writes the date of the newer information next to the old message, and brings the newer one too if it fits. Never deletes or hides a message. English only: a statement in another language is never marked.

- **Valid values:** "off", "mark"
- **Default:** `"off"`
- **When to change:** For personal information that changes over time. Cannot be used together with stale.
- **Side effect:** The text in the file does not change. Cannot be turned on together with stale.
- **Class:** instant

## Files

### `files`

The master switch. When off, files cannot be added, files are not searched in questions, and the settings below have no effect. Files that were already added are not deleted.

- **Valid values:** true, false
- **Default:** `false`
- **When to change:** If you also want documents, pictures, audio or music in the memory. Presets: documents, multimodal.
- **Side effect:** When on, file parts take a share of the text budget.
- **Class:** instant

### `files_text`

Reads the text of PDF, Word (DOCX), TXT and MD files page by page and makes it searchable.

- **Valid values:** true, false
- **Default:** `false`
- **When to change:** For written documents such as homework, reports and notes.
- **Side effect:** PDF needs an extra library (the files extra).
- **Class:** instant

### `files_ocr`

Reads the text in pictures and in scanned PDF pages. files_text must also be on for PDFs.

- **Valid values:** true, false
- **Default:** `false`
- **When to change:** For screenshots and scanned documents.
- **Side effect:** The OCR model must be downloaded. Adding files becomes slower.
- **Class:** instant

### `files_audio`

Turns speech in audio recordings and videos into text. Formats other than WAV need ffmpeg or the afconvert tool on macOS.

- **Valid values:** true, false
- **Default:** `false`
- **When to change:** For lectures, meetings and voice notes.
- **Side effect:** The speech model must be downloaded. Adding files becomes noticeably slower.
- **Class:** instant

### `files_photo`

Finds a photo without text using an English phrase (see docs/LANGUAGES.md). It does not describe the photo; it gives its name, its note and the messages next to it.

- **Valid values:** true, false
- **Default:** `false`
- **When to change:** For searches such as "red bicycle".
- **Side effect:** The photo model must be downloaded. The search phrase must be in English.
- **Class:** instant

### `files_music`

Records the name, artist, album and duration of a music file, and the messages next to it. Does not analyse the sound.

- **Valid values:** true, false
- **Default:** `false`
- **When to change:** To remember songs that were shared.
- **Side effect:** The files extra must be installed.
- **Class:** instant

### `files_keep`

The original of the file. copy: copied into a folder next to the memory. path: only its location is written. none: not kept; only the extracted text remains.

- **Valid values:** "copy", "path", "none"
- **Default:** `"copy"`
- **When to change:** none if space matters; copy if you want to reach the original later too.
- **Side effect:** copy takes up space on the disk. With none, a file cannot be processed again later by a handler added afterwards.
- **Class:** instant

### `files_max_mb`

The largest size, in MB, that a file may have. A large file is rejected.

- **Valid values:** 1 – 4096
- **Default:** `100`
- **When to change:** Lower it if the disk or the time is limited.
- **Side effect:** Processing large files takes a long time and needs more RAM.
- **Class:** instant

### `files_audio_language`

The language spoken in the audio recording. auto: the model chooses it itself.

- **Valid values:** "auto" or a language code ("tr", "en" ...)
- **Default:** `"auto"`
- **When to change:** If you know the language, write it; this prevents a wrong language being chosen.
- **Side effect:** If a wrong language is given, the text comes out garbled.
- **Class:** instant

## Speed and memory

### `ram_index`

Keeps the index for word search in RAM; search becomes faster on a large memory. The messages found do not change. Affects only a memory in a file.

- **Valid values:** true, false
- **Default:** `true`
- **When to change:** Turn it off if RAM is very limited.
- **Side effect:** When on, more RAM is used.
- **Class:** instant

### `keep_cache`

When a new message is added, updates the cache instead of deleting it; the question after the message does not wait. When deleting or correcting, that user's cache is still cleared.

- **Valid values:** true, false
- **Default:** `true`
- **When to change:** No effect if another program always writes to the same file.
- **Side effect:** When off, the first question after every record becomes slower.
- **Class:** instant

### `cache_idle_minutes`

If the memory is not used for this many minutes, the cache is removed from RAM; the next question rebuilds it. 0: never. The models stay in memory.

- **Valid values:** 0.0 – 100000.0
- **Default:** `0.0`
- **When to change:** For programs that stay open but are used rarely, for example 15.
- **Side effect:** The first question after memory is freed becomes slower. Not used in a memory with no file (in memory only).
- **Class:** instant

### `ram_links`

Keeps the links between messages in RAM from one question to the next. When warm_start is on, they are all loaded at open; otherwise they are read when first needed. When off, they are read from the file for every question. The messages found do not change.

- **Valid values:** true, false
- **Default:** `true`
- **When to change:** Turn it off if RAM is limited.
- **Side effect:** When on, RAM is used; it grows as the memory grows. When off, every question becomes a little slower. Turning it off frees RAM at once. drop_caches and cache_idle_minutes also free it.
- **Class:** instant

### `parallel_recall`

While Gemma computes the question's vector on a helper thread, the calling thread does the search work that does not need the vector (mostly keyword search). The messages found do not change. Only effective when Gemma runs on the CPU or an NVIDIA GPU and for a memory in a file; MLX, hashing, your own embedding model and a memory only in RAM do not use it.

- **Valid values:** true, false
- **Default:** `true`
- **When to change:** Turn it off in an environment that does not want threads, or when looking for a problem.
- **Side effect:** One thread is opened per memory and ends with close(). The gain is small.
- **Class:** instant

### `warm_start`

Fills the cache at open, so the first question does not wait. on: open takes that much longer. background: done in the background right after open returns. Only effective at open.

- **Valid values:** "off", "on", "background"
- **Default:** `"background"`
- **When to change:** Keep background; off for short programs that open the memory and close it at once.
- **Side effect:** With background, the first call may wait for the current warm-up step to finish; with on, open takes longer. Changing it with set has no effect until the next open.
- **Class:** instant

## CPU or GPU

### `device`

Where the Gemma model runs. auto: if an NVIDIA GPU (CUDA) is present, it is briefly raced against the CPU at open and the faster one is chosen. On a Mac with Apple silicon, if MLX is installed, the 32 bit memory runs on the Mac's GPU and the 8 bit memory on the CPU; if MLX is not installed the CPU is used and no warning is given. cpu: always the CPU. gpu: the NVIDIA GPU without a race. mlx: the Mac's GPU, at both precisions; this is the way to run 8 bit on MLX. If the requested GPU is missing or does not work, a warning is given and it continues on the CPU.

- **Valid values:** "auto", "cpu", "gpu", "mlx"
- **Default:** `"auto"`
- **When to change:** Keep auto. cpu to leave the GPU to another program; mlx to try the 8 bit memory on the Mac GPU.
- **Side effect:** Not written to the file; the same file opens on every device. At 32 bit, the vectors are the same on every device apart from rounding differences. At 8 bit, the CPU and MLX vectors differ a little: the memories retrieved may differ by device. MLX uses more memory, makes open a bit slower, and is installed separately (pip install -e '.[embed,mlx]'). For NVIDIA, onnxruntime-gpu must be installed; in that case auto makes open a bit slower.
- **Class:** instant

## Auto-selection

### `autopreset`

Experimental. Chooses the preset itself for every question. rules: simple rules that look at the words of the question, the window and the speakers.

- **Valid values:** "off", "rules"
- **Default:** `"off"`
- **When to change:** When different kinds of questions arrive, or resources are limited. Details: docs/AUTO-SELECTION.md.
- **Side effect:** A different preset may be used from question to question; follow it with last_route().
- **Class:** instant

### `autopreset_allow`

Only the presets here can be chosen. If empty, all of them are candidates.

- **Valid values:** preset names (a list or comma-separated text)
- **Default:** `""`
- **When to change:** To limit the choice to a few tested settings.
- **Side effect:** If no suitable setting is left in the list, an error is raised.
- **Class:** instant

### `autopreset_ban`

The presets here are never chosen; they are not used as the fallback either.

- **Valid values:** preset names (a list or comma-separated text)
- **Default:** `""`
- **When to change:** To keep a setting out for certain.
- **Side effect:** If all suitable settings are banned, an error is raised.
- **Class:** instant

### `max_ram_mb`

Presets whose RAM need exceeds this are not chosen. 0: no manual limit; only the free RAM is checked.

- **Valid values:** 0 or more (MB)
- **Default:** `0`
- **When to change:** On small devices, or when RAM is needed by other work too.
- **Side effect:** If set very low, no setting fits and an error is raised. It does not set a limit at the operating system level.
- **Class:** instant

### `max_latency_ms`

Presets whose time per question exceeds this are not chosen. 0: no limit.

- **Valid values:** 0 or more (ms)
- **Default:** `0.0`
- **When to change:** When answer time matters. Measure on this device first with calibrate.
- **Side effect:** If set very low, no setting fits and an error is raised.
- **Class:** instant
