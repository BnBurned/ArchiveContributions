# Files

vB7 can remember files as well as the conversation. The chat model does not open the file: vB7 turns what is inside into text on your own computer while recording, and when a question arrives it gives the model only the text that was found.

| Type | Setting | What is recorded? |
|---|---|---|
| PDF, Word (DOCX), TXT, MD | `files_text` | The whole text, page by page |
| Pictures, scanned PDF | `files_ocr` | The text inside |
| Audio recording, video | `files_audio` | The speech as text, with time ranges |
| Photo without text | `files_photo` | The meaning of the picture, for searching |
| Music | `files_music` | Name, artist, album, duration |

For all of them, the file's name, date, note and the messages next to it are also stored. All the features are off at first. `documents` turns on only the written documents, `multimodal` turns on everything. You can also choose each one separately:

```toml
files = true
files_text = true
files_ocr = true
files_audio = false
files_photo = false
files_music = true
```

## Adding a file

For PDF, picture, audio and music, `pip install -e ".[files]"` and the models needed are installed ([Install](INSTALL.md#file-support)). TXT and MD need no extra library.

```python
from archive.vb7 import Archive

mem = Archive.open("with-docs.sqlite3", config="documents")
open("homework.txt", "w", encoding="utf-8").write("Question 3: What do mitochondria produce?")  # example file
mem.add_session("2026-09-14", [("Ada", "Here is my biology homework.")], sid="s1")
file_id = mem.add_file("homework.txt", sid="s1", note="biology homework")
print(mem.file_status(file_id)["status"])
print(mem.recall("What was asked in the homework 3 months ago?", now="2026-12-19"))
```

- `sid` attaches the file to that session. If it is not attached to a session, give `date`.
- `note` is optional, but it makes searching easier; for photos especially, write a short note.
- If you give `background=True` for large files, the work continues in the background. `mem.wait_files()` waits until it finishes.
- If audio and music get mixed up, state the type yourself: `kind="audio"` or `kind="music"`.

The answer shows the source: `[file homework.pdf, page 2 @ 2026-09-14]`.

## Statuses

| `status` | Meaning |
|---|---|
| `ready` | The file has been processed |
| `pending` | Waiting to be processed; `mem.process_pending()` continues it |
| `partial` | Part of it has been processed |
| `reference` | Its contents were not read; it is found only by its name, date, note and the messages next to it |

The reason is written in `mem.file_status(file_id)["processors"]`. If you turn on a type later, `mem.process_pending()` also processes the old files; for this, the original file must still be there.

## Searching by date

If the question mentions both a file ("homework", "PDF", "photo", "recording" and so on) and a date ("3 months ago", "last week", "in September"), the files from that date are brought to the front. The date is calculated from today; give `now` for another day. Questions in other languages can also bring a file in, with EmbeddingGemma ([Languages](LANGUAGES.md#questions-about-files)).

## Listing and deleting

```python
for d in mem.files():
    print(d["name"], d["date"], d["status"])
original = mem.file_path(file_id)
print(mem.forget(file=file_id, dry_run=True))   # only counts, deletes nothing
mem.forget(file=file_id)
```

Deleting removes the extracted text, the index and the copy vB7 keeps. It does not touch the first file you added yourself. Deleting a session or a user also deletes their files.

If you give `user` together with `file`, only that user's file is deleted and the other data stays.

When you move or back up the memory, copy the `<file>.files` folder too.

## Command line

```bash
python -m archive.vb7 add-file with-docs2.sqlite3 homework.txt --date 2026-09-14 --config documents
```

```bash
python -m archive.vb7 files with-docs2.sqlite3
```

## Limits

- **Photos:** the question must be in English when searching. When there is no suitable picture, a wrong one may come back or an existing one may not be found; accuracy has not been measured.
- **Audio** transcripts may contain errors, more so in some languages. Check important words against the original.
- **OCR** is not for handwriting and reads Latin letters only; it lacks a few accented ones. On pages with several columns, lines may get mixed up, and ı and i may be confused. Sideways text is not read.
- **Text files** that are not UTF-8 are read in a guessed code page; a warning in the file's status says so when that is uncertain.
- What works in which language: [Languages](LANGUAGES.md).
- **Encrypted PDFs** cannot be read.
- In a memory where the vector is stored with 128 numbers (`vector_size`) or searched with them (`vector_by_window`), the text of files may not come up in answers.
- So that a long document does not take the place of the conversation, only part of the budget is given to files; a whole document does not come in for a single question.
- The text inside files is data. Do not present it to your model as instructions.
