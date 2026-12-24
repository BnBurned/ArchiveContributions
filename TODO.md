# TODO

What is done, in progress and planned. Last update: 2026-12-24.

## Next, in this order

1. [ ] **Prepare the question while the user types**, so that the time EmbeddingGemma needs is not noticed. The application has to pass on the unfinished text. Results do not change.

## Later

- [ ] Fine-tune EmbeddingGemma, only with better training data than the vector corrector had. All stored messages would have to be processed again.
- [ ] Train a model that is smaller and faster than EmbeddingGemma. It must work in all languages.
- [ ] Try bekko-embedding-v1-a25m, a light multilingual model (optional).
- [ ] Test on Linux, Windows and NVIDIA. Only macOS on Apple silicon has been tested.
- [ ] Publish vB6 on GitHub. Only when the owner asks for it.
- [ ] Published vB5: a new installation can get `tokenizers` 1.0, with which EmbeddingGemma does not start. It needs the limit `<1`, as in vB6.

## Known defects

- [ ] The search with 256 numbers (default from a 6k window on) finds slightly fewer of the needed messages than 768 on invented conversations in 22 languages; the two older test conversations showed no clear difference there. The owner decides about the default.
- [ ] With files on, an ordinary question near a file's topic can bring in a passage of that file.
- [ ] The token estimate is often too low for some languages (Finnish, Hungarian) and for models that count tokens very differently (some count several per character). Until then: a smaller `window`.
- [ ] Some date phrasings are not read outside English, for example inflected forms.
- [ ] A very long question can take more room than the window.
- [ ] Without a given `now`, the current day is taken in UTC.
- [ ] `edit()` accepts the ID of a session.
- [ ] `resolve_dates = false` has no effect together with `compact_pack`.

## Tried, not used

- Training granite-embedding-97m-multilingual-r2 to replace EmbeddingGemma: dropped by the owner before it was started (2026-12-24). Its 32 bit file was not tried.
- [x] Vector corrector: a small trained table that adjusts the question's vector before the search. It helped on invented conversations it had not seen, but not on the older test conversations. Not in the product.

## Done in vB7

- [x] 32 bit is back as a choice; 8 bit is the default. No automatic choice.
- [x] Mac GPU support through MLX.
- [x] Fewer link lookups, links kept in RAM (`ram_links`), keyword search at the same time as EmbeddingGemma (`parallel_recall`).
- [x] Much smaller access record; history and forgetting stay fast in heavily used memories.
- [x] Shorter vectors: `vector_size` for the file, `vector_by_window` for the search.
- [x] Fix: removed text could stay in the RAM of another busy connection.
- [x] Fix: writing the access record could be skipped while another thread was reading.
- [x] Test runner: ten tests that failed because of the runner now run; temporary files are removed.
- [x] Licence rewritten: all rights reserved, no use without written permission.
- [x] Every language: token lengths, keyword search (also for scripts without spaces), dates from Unicode CLDR data, questions about files. No rules for single languages other than English.
- [x] Documents, comments and messages in English, checked twice.
- [x] Lighter models tried (granite-embedding-97m-multilingual-r2, mdbr-leaf-ir): faster, but they find clearly fewer of the needed messages from 4k to 16k. EmbeddingGemma stays.

## Done in vB6

- [x] EmbeddingGemma is the only embedding model; Potion, BM25 and the learned ranker were removed. Older files are converted.
- [x] 8 bit model in the package.
- [x] Scoring in Rust, with Python as the fallback; faster packing.
- [x] Word index kept in RAM, caches kept, warm start in the background.
- [x] Works offline after installation.
