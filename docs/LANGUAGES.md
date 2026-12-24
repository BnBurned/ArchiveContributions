# Languages

You can record and ask in any language; there is no setting for it. Some features work the same everywhere, some know many languages, and some know only English.

## What works in every language

- **Meaning search.** EmbeddingGemma is multilingual. `hashing`, which is for tests only, does not understand meaning.
- **Keyword search.** Shared words are found in every script:
  - Chinese, Japanese, Thai, Lao, Khmer, Myanmar and Korean text is matched by overlapping pairs of characters.
  - Words of Indian scripts are not broken at vowel signs.
  - Optional Arabic and Hebrew vowel marks do not matter.
  - Full-width and half-width forms and the digits of other scripts match the usual ones.
  - In file search, except for Korean, very frequent character pairs are ignored and the other pairs count a little less than words.
- **Memory budgets.** The token estimate counts characters of other scripts for more, so that a pack in, for example, Chinese, Arabic, Hindi or Greek stays near its budget. Such a pack holds fewer messages than before: the old estimate let it grow far beyond the budget. Digits next to such text count too, since many tokenizers give each digit a token. Lines made only of ASCII are counted like English, so a pack of very short messages can go a little over its budget.
- **Long previous messages.** With `context_index = "prev"`, a long previous message in a language without spaces is shortened too.
- **Recording, deleting, user separation and file text** do not depend on the language. Pictures and audio have the limits below.

Memory files written earlier get the new word index when they are opened. A file that holds only plain English text is not rewritten. An older version can still open the file; what it adds is indexed again the next time the new version opens it.

## What is read in many languages

### Dates

Relative days, weeks, months and years ("yesterday", "last week", "3 days ago"), weekdays with "last" and "next", and written dates are read in English and in the languages the Unicode CLDR has data for. English has its own rules; the other languages use the CLDR's words (`archive/date_data.json.gz`, licence: [Unicode License v3](../archive/licenses/UNICODE_LICENSE.txt)). The file is read on first use, and never for an English text.

Where it shows:

- **Date notes** (`resolve_dates`, on by default): `hier [2026-09-16]`. The compact pack always writes them.
- **`date_search`** (off by default): a period in the question is read. Words such as "since", "before", "between ... and" and "when" questions are understood in English only, so a period read from another language only favours messages (`boost`), even with `filter`. `since` and `until` given by you are a hard limit in every language.
- **Files:** a date or a month in a question about a file favours the files of that period.

Precision comes first, so some expressions are left alone. In every language:

- A date without a year and a vague amount such as "a few days ago" get no date note.
- A quantity that goes on is not read, such as "2 years and a half".
- All-numeric dates are read only in the form YYYY-MM-DD; 03/04/2023 is not read.

In languages other than English:

- An English text is never read as another language.
- A single word is read only when its language is clear from the text or from the word itself.
- A phrase with two meanings is not read, for example Hindi "कल" (yesterday or tomorrow).
- "In 3 days" is used for search but no date note is written for it.
- Of other calendars, only Thai Buddhist years are converted.
- Spelled-out numbers above 99 are not read; digits work.
- Only the CLDR's wording is known. Other phrasings, case forms and expressions such as "a few days ago" are not read. Examples: Russian "в марте", Hindi "पिछले सप्ताह", Bengali "গত সপ্তাহে", Hebrew "בשבוע שעבר", Turkish "geçen haftaki".

A memory file written earlier keeps the date notes already worked out for its messages; `reindex` works them out again.

### Questions about files

For an English question, words such as "file", "PDF" or "photo" show that it is about a file. A question in another language is compared by its meaning with a few English example sentences. This needs EmbeddingGemma; with another embedder, only a file name or a good enough match of the file's own text brings a file in.

### Text files

A TXT or MD file that is not UTF-8 and has no byte order mark is read in the code page it looks most like. When that is uncertain, the file's status carries a warning. Very short files can be judged wrongly.

## What is English only

| Feature | What happens in another language |
|---|---|
| Outdated-fact marking (`updates`) | No statement is marked |
| Date connectors and "when" questions (`date_search`) | The period only favours messages |
| Question wording for `autopreset` | Only date words count, as a time question; the window and speaker rules work as usual |
| Splitting a question at words such as "and" (`decompose`) | It splits only at punctuation and at English words |
| Photo search (`files_photo`) | The search phrase must be in English |
| Stop-word lists for keyword work | Frequent words of other languages are not left out |
| Notes and labels the program writes into a pack | They stay in English: the no-match, empty-period and outdated-fact notes, file headers, "previous message", "# files" |

The reference line of a newly added file carries English words only. Files added earlier keep theirs, and also keep the location words stored with their parts.

## Limits

- **The token count is an estimate.** vB7 has no setting for your model's own tokenizer. Some byte-based tokenizers need many more tokens than the estimate for Chinese, Japanese, Indian and Southeast Asian scripts. Latin-script languages with few accented letters, such as Finnish and to a lesser degree Hungarian or German, are counted like English and can be under-estimated. If your counter gives a higher number, make `window` smaller.
- **Keywords:** a single Chinese or Japanese character is not found inside a longer run of text. There is no stemming, and spelling variants are not joined (Arabic hamza forms, Persian and Arabic forms of the same letter).
- **Names:** speaker priority needs the speaker's name to stand as a separate word, and so does a file name given without its extension. Such a name inside Chinese or Japanese text written without spaces, or with a Korean particle attached, is not found. A file name with its extension is found anywhere.
- **`no_match`:** its thresholds were measured on English. The check that a name of the question occurs in the memory needs capital letters.
- **Pictures:** OCR reads Latin letters only and lacks a few accented ones. It warns when a long line of text comes out nearly empty; short words in other scripts may pass without a warning.
