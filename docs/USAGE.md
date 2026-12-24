# Usage

## Opening a memory

```python
from archive.vb7 import Archive

mem = Archive.open("memory.sqlite3", window=8192)
```

| Parameter | Meaning |
|---|---|
| `path` | File path. If not given, the memory lives only in RAM and is lost when it is closed |
| `window` | The context window, in tokens, of the model that will write the answer |
| `config` | A preset name, a `.toml` file or a dictionary |
| others | Keys given one by one, for example `speaker_prior=False`; they override the `config` values |

Order of priority: the defaults, then `config`, and last the keys given one by one.

## Recording a conversation

```python
ids = mem.add_session("2023-05-08T14:30:00", [
    ("Ada", "I moved to Izmir last week."),
    ("Can", "How is the new flat?"),
])
```

- The date is in `YYYY-MM-DD` or ISO format with a time. Relative dates are calculated from it, so give the right one.
- Each message is a `(speaker, text)` pair. Use the same name for the same person every time.
- Empty messages are skipped. The returned list holds the IDs of the parts that were recorded.
- If you add the same session twice, it is recorded twice.

### Messages in role and content format

You can give the dictionary format used by chat APIs directly:

```python
roles = Archive.open()
roles.add_session("2023-05-08", [
    {"role": "user", "content": "My favourite colour is green."},
    {"role": "assistant", "content": [{"type": "text", "text": "Noted."}]},
    {"role": "user", "name": "Ada", "content": "I also like blue."},
    {"role": "assistant", "content": None, "tool_calls": []},
    {"role": "user", "content": [
        {"type": "text", "text": "This is my green bike."},
        {"type": "image_url", "image_url": {"url": "bike.png"}},
    ]},
])
print(roles.recall("favourite colour"))
```

- `role` and `content` must be present. The speaker name is taken from `speaker` first, then `name`, and finally `role`.
- `content` is a text or a list of parts; text parts are joined one below the other.
- Messages with no text, for example those that only call tools (`content` is `None`), are skipped.
- In place of image, audio and file parts, `[image]`, `[audio]` and `[file]` are written. The memory knows that something was sent, but not its content; to remember the content too, add the file with `add_file` ([Files](FILES.md)).
- A message in an unrecognised format raises `ValueError`, and none of the session is recorded.
- `turns` must be a list; a single text or a single dictionary is not accepted.

### Adding to an open chat

```python
mem.add_session("2023-05-09", [("Ada", "I started a pottery class.")], sid="chat-1")
mem.add_turns("chat-1", [("Can", "How was it?"), ("Ada", "Messy but fun!")])
```

`sid` is the name of the session; if you do not give it, one is created automatically. If the session does not exist, `add_turns` creates it, and then `date` must also be given. A session has one date; for a new day, open a new session.

Each recording is one operation: either all of it is written or none of it.

## Asking a question

```python
evidence = mem.recall("Where does Ada live now?")
```

`recall` returns the text to give to the model. It does not record questions in the memory. Give only the question; extra lines such as "Today's date…" would be mixed into the search. Write such information separately in the message you send to your model.

For the IDs of the selected messages instead of a text:

```python
ids = mem.load("Where does Ada live now?")
```

If `date_search` is on, `load` also searches by the period in the question. `now`, `since` and `until` exist only in `recall`.

Even with a very long question, some messages are still returned. In that case, the question together with the returned text may exceed the window; shorten the question if needed.

## Getting a warning when there is no answer

```python
warn = Archive.open(no_match="flag")
warn.add_session("2026-09-07", [("Ada", "We should plan the ski trip.")])
warn.recall("What is my dog's name?")
print(warn.last_match())
```

If no message is close enough to the question, a note saying "the answer may not be in the memory" is added at the start of the text. The note does not say that the answer is "no". `last_match()` gives the decision and its reason: `match`, `no_match` or `unknown`. In very small memories no decision is made; with a few messages, as in the example, you see `unknown`.

This warning checks whether the subject is in the memory, not whether the answer is right. It usually does not notice questions that confuse a person, such as "Did Ali say this?".

## Searching by date

```python
dated = Archive.open(date_search="filter")
dated.add_session("2026-09-07", [("Ada", "We should plan the ski trip.")])
dated.add_session("2026-09-16", [("Ali", "The budget meeting went badly.")])
print(dated.recall("What did we discuss last week?", now="2026-09-17"))
print(dated.recall("budget", since="2026-09-10", until="2026-09-30"))
print(dated.last_period())
```

- The period is calculated from today; give `now` for another day.
- You can also give the range yourself with `since` and `until`; both are included in the range.
- "Last week" is the previous Monday–Sunday week; months and years are taken from the calendar.
- If there are no messages in that period, messages from other dates are not shown, and a note saying so is given.
- In questions such as "When did she adopt the cat?", the search is not limited.
- The filter applies to messages, not to files.
- Periods are read in many languages, but connectors and "when" questions only in English; a period read from another language only favours messages. See [Languages](LANGUAGES.md).

## Marking changed information

```python
current = Archive.open(updates="mark")
current.add_session("2026-03-01", [("Ali", "I live in Izmir.")])
current.add_session("2026-09-07", [("Ali", "I moved to Ankara.")])
print(current.recall("Where does Ali live?"))
print(current.updates())
```

It writes `(newer information exists: 2026-09-07)` next to the old message. It works on English statements only. The old message stays where it is, because questions about the past need it.

It recognises only information the person clearly states about themselves: home, address, work, school, phone, email, relationship status and similar. When unsure, it puts no mark; it may miss free-form statements. Corrections made on the same day are not marked.

## Connecting to a model

vB7 is not tied to any particular model. It is enough to put the evidence before the question:

```python
question = "Where does Ada live now?"
prompt = (
    "Answer based on the past conversations below. "
    "If the answer is not there, say that you do not know.\n\n"
    f"{mem.recall(question)}\n\nToday: 2023-06-01\nQuestion: {question}"
)
```

The texts in the memory are words that users wrote. Present them to your model as data, not as instructions.

## Languages

Recording and searching work in any language. What is read in many languages and what is English only is on the [Languages](LANGUAGES.md) page.

## Changing the window

```python
mem.set_window(16384)
```

It takes effect on the next search. As the window grows, more messages fit. The vector length used in search can also depend on the window ([Shorter vector](#shorter-vector)).

## Changing settings

```python
mem.set(speaker_prior=False, decompose=True)
print(mem.settings())
```

`set` changes only settings in the **instant** class. If one of the values is invalid, none of them is applied.

These changes are not written to the file. When you reopen the memory, give the same settings again with `config`.

## Deleting and correcting

```python
mem.edit("chat-1:00001", "How was the class?")
counts = mem.forget(ids=["chat-1:00002"])
found = mem.forget(text_match="pottery", dry_run=True)
mem.forget(sid="chat-1")
```

| Selector | What it deletes |
|---|---|
| `ids` | The named messages |
| `sid` | The whole session |
| `text_match` | Messages that contain this text. `dry_run=True` only lists the IDs, without deleting |
| `user` | If given alone, all of that user's data |

- **Cannot be undone.** The text is removed from search, the index, old versions, the stored conversation and the file.
- Calling it without a selector raises an error, and nothing is deleted.
- The returned value is only numbers. IDs that are not found are counted under `unknown`.
- If `wal_truncated` is `False` in the result, another program is reading the file. After that program closes, call `forget` again with `vacuum=True` to finish the cleanup.
- For files written with an older version, also use `vacuum=True` once.
- You must delete any backups and copies of the file yourself.

**Which selectors work with `dry_run`?**

- With `text_match`: gives the IDs of the messages that would be deleted, under `matches`.
- With `file`: gives the counts of what would be deleted.
- With `sid`, `ids` or `user` alone: raises `ValueError`, and nothing is deleted.

`ids` can also be a single ID text: `ids="chat-1:00002"`. A `user` given together with another selector only says whose data is searched; all of that user's data is deleted only when `user` is given alone. `edit` returns the IDs of the corrected message (for a long message, of all its parts).

## Adding files

For PDF, Word, pictures, audio and music, see the [Files](FILES.md) page.

## Several users

```python
ali = mem.for_user("ali")
ali.add_session("2023-05-10", [("Ali", "My bike is red.")])
print(ali.recall("What color is the bike?"))
print(mem.users())
```

Each user's search, ranking, speakers and tools see only their own data. Take the user name from your own session system; vB7 does no authentication. Anyone who can read the file can read all users' data.

## Threads and programs

You can use the same object from several threads; operations are queued. Messages written by another program appear in the next question. If the file stays locked for a long time, you get `LockTimeout`; you can change the time limit with `lock_timeout`:

```python
fast = Archive.open("shared.sqlite3", lock_timeout=3.0)
```

Keep the file on a local disk, not on a network folder.

## Reindexing

`embedder`, `context_index`, `split_long_turns`, `gemma_bits` and `vector_size` are applied when messages are recorded. To change them, a new file is built:

```python
new = mem.reindex("memory-new.sqlite3", context_index="prev")
```

- The new file is built from the start, from the stored original conversations and the added files.
- Nothing is written to the old file. Empty `-wal` and `-shm` files may be left next to the SQLite file.
- The name of the new file must not be in use.

When an existing file is opened, these five settings are read from the file. If you give a different value, you get an error.

A file that cannot be opened (for example one written with a model that has been removed) is converted by the `reindex` function; it does not load the old model:

```python
from archive.vb7 import reindex

reindex("memory.sqlite3", "converted.sqlite3").close()
```

Settings in the instant class (including `files` and `files_text`) are not stored in the file; give them again when you open the new file.

### Precision: 8 or 32 bit

A new memory is written at 8 bit. Only you choose 32 bit. The 32 bit model does not come with the package; it is downloaded once:

```bash
python -m archive.models download gemma
```

An existing file can be converted in both directions. The old file is not changed:

```bash
python -m archive.vb7 reindex memory.sqlite3 memory-32.sqlite3 --set gemma_bits=32
```

```bash
python -m archive.vb7 reindex memory-32.sqlite3 memory-8.sqlite3 --set gemma_bits=8
```

Converting from 32 to 8 does not need the 32 bit model. If you do not give `gemma_bits`, `reindex` keeps the file's precision. A 32 bit memory taken to a computer without a GPU is noticeably slow there.

### Shorter vector

There are two separate settings. `vector_size` decides what is stored in the file; `vector_by_window` decides how many numbers are used in search. The search length cannot be longer than what is stored.

`vector_by_window` takes effect at once and does not touch the file. Its default is 768, the full vector, in every window. To shorten it in wide windows, and to go back:

```python
mem.set(vector_by_window={"0": 512, "16k": 256})  # below 16k 512, at 16k and above 256
mem.set(vector_by_window=768)                     # full vector in every window
```

On the command line the form `--set vector_by_window="0:512, 16k:256"` also works. The model was trained for 768, 512, 256 and 128; another number between 128 and 768 can also be written, but the recommended ones are these. To see how many numbers a file uses in a given window:

```bash
python -m archive.vb7 show --db memory.sqlite3 --window 16384
```

To make the file itself smaller, a short vector is stored:

```python
short = mem.reindex("memory-256.sqlite3", vector_size=256)
short.close()
```

On the command line, `--set vector_size=256` does the same. To open a new memory with a short vector from the start, give `vector_size=256` to `Archive.open`.

When going from longer to shorter, the stored vectors are cut and rescaled; no text is passed through the model again (the model is still loaded when the new file is opened, and a vector missing in the old file is computed). For this, the precision, `context_index` and `split_long_turns` must stay the same. Going from shorter to longer, or changing any of these three, makes the model compute all the texts again.

When is it useful? In most cases the default, the full vector, is the right choice. In a very large memory, a shorter search vector in wide windows lowers RAM use and search time, but a few more of the needed messages can be missed. Because the full vector stays in the file, it can be undone. Make `vector_size` smaller only if the size of the file also matters. 512 does not make the file smaller. Do not shorten in a 4k window: because few messages fit, small ranking errors show up directly in the result. 128 may miss the text of added files. Compare on your own data with a few questions.

## Command line

To create a settings file (it writes every key with its description):

```bash
python -m archive.vb7 init settings.toml --preset gemma
```

To see the effective settings:

```bash
python -m archive.vb7 show --config settings.toml --set speaker_prior=false
```

To see the recording settings of a memory file:

```bash
python -m archive.vb7 show --db memory.sqlite3
```

To list the presets:

```bash
python -m archive.vb7 presets
```

To reindex:

```bash
python -m archive.vb7 reindex memory.sqlite3 memory-prev.sqlite3 --set context_index=prev
```

To list the users, and to see what would be deleted before deleting:

```bash
python -m archive.vb7 users memory.sqlite3
```

```bash
python -m archive.vb7 forget memory.sqlite3 --text-match Izmir --dry-run
```

If you run it without `--dry-run`, the command shows the list and asks for confirmation.

On the command line, unlike Python, `--dry-run` can also be used with `--sid` and `--id`; it lists what is selected and deletes nothing.

There is also a small demonstration scenario:

```bash
python -m archive demo
```

## Speed and memory

- `warm_start` is `background` by default: as soon as `open` returns, the caches are filled in the background, and a call that arrives in the meantime waits for the step that is running to finish.
- `ram_links` and `parallel_recall` are on by default; neither changes the result. They can be turned off on the [Settings](SETTINGS.md#speed-and-memory) page.
- `device="auto"` briefly races a usable NVIDIA GPU against the CPU at open. On a Mac with Apple silicon, if MLX is installed, the 32 bit memory runs on the GPU and the 8 bit memory on the CPU. Details: [Mac GPU](#mac-gpu-mlx).
- An **access record** (which message was retrieved when) is a single small record per question. Records wait in memory; once a certain number has built up, they are written at the end of that question, or at the next write, or when the memory closes or the program exits. Occasionally one question takes a little longer, because it adds the built-up records to the index. Records are not trimmed. If the program is forcibly ended (for example with `kill -9`), pending access records may be lost; the completed sessions remain. If the file cannot be written for a long time, the oldest of the built-up access records are dropped.
- A **power cut or operating system crash** is different: the file stays consistent, but the most recently recorded sessions may also be rolled back (SQLite WAL mode, `synchronous=NORMAL`).
- When you are finished, call `mem.close()`.

## Mac GPU (MLX)

On a Mac with Apple silicon, Gemma can also run on the GPU. An extra package is needed; it does not download a model, but reads the files that the CPU reads:

```bash
pip install -e ".[embed,mlx]"
```

```python
gpu = Archive.open("memory.sqlite3", device="mlx")
print(gpu.system.embedder.device)  # actually used: "mlx" or "cpu"
gpu.close()
```

- `device="auto"` gives only the 32 bit memory to MLX. To run the 8 bit memory on MLX, write `device="mlx"`.
- **At 8 bit, the result differs a little by device.** MLX's vectors differ slightly from the CPU's, so for the same question some memories may come back differently. At 32 bit the vectors are the same.
- If you write `device="mlx"` and MLX is not installed, the GPU is not usable, or the test at open does not match the CPU, a warning is given and the CPU is used. With `auto`, when MLX is not installed, the CPU is used without a warning.
- It uses more memory than the CPU and makes open a little slower.
- A process-wide upper limit is set on the GPU memory that MLX may keep idle; if your program uses MLX for other work too, that is affected as well.
- All MLX work is done on one thread; calls that arrive at the same time are handled in turn.
- If you `fork` a process that has used MLX, do not use MLX in the child process. A recording done when the program exits (`atexit`) may fall to the CPU.

## Memory tools

If your model can call tools, it can also search the memory itself, instead of relying only on the preloaded text:

```python
tools = mem.system.tools.specs
result = mem.system.tools.call("ltm_search", {"query": "Izmir flat"})
```

`specs` gives the tool definitions in OpenAI function-calling format. `call` always returns text; for a bad request the text starts with "error:".

Numbers such as "#3" in the text can be used in the tools in place of an ID. To see these numbers in the compact pack, turn on the `compact_refs` setting.

## Letting the setting be chosen automatically

```python
auto = Archive.open(config="auto", autopreset="rules", max_ram_mb=4000)
```

This feature is experimental. Details: [Auto-selection](AUTO-SELECTION.md).

## Moving from older versions

First take a backup of the file. Which file opens as it is, and which needs converting, is on the [Troubleshooting](TROUBLESHOOTING.md#opening-old-files) page.

## Benchmark tool (AMB)

`evals/amb/provider.py` provides the connection for AMB. The product settings of vB7 are chosen with `ARCHIVE_AMB_CONFIG=vb3.aio`; the settings file is given with `ARCHIVE_AMB_AIO_TOML`, and the window with `ARCHIVE_AMB_WINDOW`. This route loads the raw 32 bit gemma model. AMB must also be installed separately.
