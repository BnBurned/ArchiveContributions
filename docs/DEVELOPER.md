# Developer guide

## Folders

| Path | Contents |
|---|---|
| `archive/vb7.py` | The entry point of vB7 |
| `archive/vb42.py`, `vb42_cli.py`, `archive/files/` | File support, converting old files, command line |
| `archive/vb3_aio.py`, `vb3_aio.toml` | Settings, presets and the actual memory code |
| `archive/nomatch.py`, `datesearch.py`, `updates.py` | "I don't know" warning, search by date, up-to-date marker |
| `archive/native.py`, `rust/` | Loader of the compiled part and the Rust source |
| `archive/textsplit.py`, `ctxindex.py` | Splitting long messages and index text |
| `archive/aio_presets.py` | Data of the presets by purpose |
| `archive/aio2.py`, `rerank.py` | Reranker levels, cross-encoder |
| `archive/limbo/` | Candidate collection, scoring, packing, speaker priority, compact pack |
| `archive/ltm/` | Long-term memory: memory and SQLite stores, keyword score |
| `archive/stm/` | Short-term memory |
| `archive/embed/` | Embedding models and device selection; `mlx_gemma.py` is Gemma on the Mac GPU |
| `archive/shorten.py` | Shortening stored vectors without running the model (search and `reindex`), thresholds for the length per window and for intermediate lengths |
| `archive/limbo/helper.py` | Helper thread for `parallel_recall` |
| `archive/context/` | Budget, text rendering, memory tools |
| `archive/models.py`, `modelhome.py`, `quantize.py` | Model catalogue, download, 8 bit production |
| `archive/autopreset.py`, `resources.py` | Selection per question, RAM and time checks |
| `archive/dates.py`, `datelang.py` | Resolving dates: English rules; other languages from `archive/date_data.json.gz` |
| `scripts/gen_date_data.py` | Writes the date data from the Unicode CLDR |
| `archive/casefold.py` | Folding and word splitting for every script |
| `archive/tokens.py` | Token estimate |
| `archive/files/encoding.py`, `intent.py` | Guessing the encoding of text files; file questions in other languages |
| `archive/contracts.py` | Shared data types and `LimboConfig` |
| `evals/` | Benchmark code and old methods used only for comparison; `archive/` does not import them |
| `tests/` | Tests |

## Call chain

`archive.vb7.Archive` derives from `archive.vb42.Archive`, which derives from `archive.vb3_aio.AIOMemory`. `AIOMemory` turns the settings into `LimboConfig` and store options; underneath, `MemorySystem`, `Limbo` and the store work. Recording is in `AIOMemory.add_session`, and search is in `AIOMemory.recall`.

## Tests

```bash
python -m pytest -m "not slow"
```

```bash
python -m ruff check .
```

First install the tools:

```bash
pip install -e ".[dev,embed,files]"
```

The `files` extra is needed for some file tests. `ruff` shows warnings that have not yet been fixed in the repository (most of them line length). Tests marked `slow` need network access or a model download.

## Compiled part

The Rust source is in `rust/src/`. The Python path is the reference: the compiled part must give the same result, and if it is missing, Python keeps working. After changing the source, build again:

```bash
python -m archive.native build
```

The version number in `rust/Cargo.toml` and in `archive/native.py` must be the same; if they differ, the binary is not loaded. For comparison, use `ARCHIVE_NATIVE=0`.

## Adding a new setting

1. Add a behaviour that changes the result to `LimboConfig`, with a default that is off.
2. In the `SWITCHES` table in `archive/vb3_aio.py`, write its name, type, default and class.
3. In `build_config`, connect the new key to the `LimboConfig` field.
4. If there are settings that cannot be used together, add them to `check_combination`.
5. Add a block with its description to `archive/vb3_aio.toml`; `init` uses this file.
6. Write two tests: one showing that the output does not change when it is off, and one showing that it really has an effect when it is on. If it is only a speed or memory setting, show that the results are the same when it is on and off.

## Adding a new preset

In `archive/aio_presets.py`, add the settings to the `PRESET_SETTINGS` dictionary, and its purpose and suggested window to the `PRESET_INFO` dictionary.

## Adding a new embedding model

The model object must provide `embed(texts)` and a unique `embedder_id`. Models that use a separate prompt for questions and messages also define `embed_query`. Add the model to the `get_embedder` function in `archive/embed/__init__.py`, to the `EMBEDDERS` list in `archive/vb3_aio.py`, and, if its files are to be downloaded, to the `archive/models.py` catalogue with a fixed revision and checksums.

## Rules

- A new feature that changes the result comes off by default. Only speed and memory settings may come on by default.
- A missing model is not silently replaced with another model; an error is raised.
- Settings are chosen on development data; test data is only for the final evaluation.
