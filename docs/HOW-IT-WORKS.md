# How does it work?

## Three layers

| Layer | What it holds | Lifetime |
|---|---|---|
| Short-term memory | The current question or task | For the length of the task |
| **Limbo** | The messages chosen for that question, fitted into the window | Emptied when the question changes |
| Long-term memory | All messages, sessions and the links between them | Permanent |

Limbo is the workbench between long-term memory and the model: it is emptied at every question, and only what that question needs is put in.

## While recording

1. A node is created for the session, and a node for each message. A message is stored with its speaker and date.
2. Long messages are split into parts.
3. Each message is connected to its session ("in session") and to the previous message ("next"). In this way a **graph** is formed.
4. The message's **embedding**, that is, the sequence of numbers that represents its meaning, is computed with EmbeddingGemma. If `vector_size` is smaller than 768, only its beginning is stored. Search uses the full vector; `vector_by_window` can shorten it according to the window.
5. The word index is updated.
6. vB7 also keeps the original conversation; `reindex` uses it.
7. The date of words such as "yesterday" is calculated once here and stored; it is not recalculated during a question.

All these steps are one operation. If one of them fails, nothing is written to the file.

## When a question arrives

### 1. Budget

A share is set aside for the answer, the system message, the tool definitions and the live chat. The remaining space belongs to Limbo. The number of tokens is estimated from the length of the text and the script it is written in, so as not to depend on the language model.

### 2. First candidates

Two searches work together (with `parallel_recall` on, while the question's embedding is being computed, a keyword search is also run):

- **Meaning search** finds the messages whose embedding is closest to the question. It catches different wording such as "Adopted a pet" and "got a cat".
- **Keyword search** looks for shared words using a keyword score (tf-idf, balanced by message length). It is strong with names and specific terms. In scripts written without spaces between words, and in Korean, it compares pairs of characters ([Languages](LANGUAGES.md)).

### 3. Spreading through the graph

From the messages found, at most two steps are taken along the links. The answer is often right before or after the message found. The score decreases as the steps increase.

### 4. Scoring

The meaning, keyword and graph scores are added together. If the question contains the name of exactly one speaker, **speaker priority** raises that speaker's messages. An optional **reranker** re-orders this list with a separate model that reads the question and the message together. It needs a separate model file and makes search noticeably slower.

For a memory in a file, the scoring is done in the compiled (Rust) part; otherwise Python does the same work and the result does not change ([Install](INSTALL.md#compiled-part)).

### 5. Packing

Starting from the best candidate, messages are added until the budget is full. When `cost_packing` is on, the space taken by long messages is also counted. A message that does not fit is skipped, and the next one is looked at.

There is one exception: if the question is so long that it leaves no room in the budget, one third of the share set aside for an empty question is still given to messages.

### 6. Display

The selected messages are arranged in time order. The calculated date is written next to relative dates: `yesterday [2023-05-07]`.

- Sessions from the same day do not get mixed up; each session's messages stay together in their own order.
- A session that runs past midnight counts as a session of the day it started.
- No date is guessed. No date is written for partial expressions such as "2-3 weeks ago", for vague expressions such as "a few weeks ago" or "a few days ago", or for days whose year is not stated ("May 3"). The message's own date is always shown. Dates are read in many languages ([Languages](LANGUAGES.md)).
- In the display, a line inside a message that looks like a layout line (such as `[memory] ...`) gets `> ` at its start. The stored text does not change. This is not counted as a security measure; still give the text to your model as data.

The usual format:

```
[memory] Ada @ 2023-05-08 (#1)
  I finally adopted a cat yesterday [2023-05-07]!
```

Compact pack (`compact_pack`):

```
# 2023-05-08
Ada: I finally adopted a cat yesterday [2023-05-07]!
Can: That's great, what is the name?
```

In the compact pack, labels are not repeated, and other messages take the freed space. When `neighbour_turns` is on, the messages before and after the best messages are also added. The order is: first the best messages, then their neighbours, and last the rest of the list.

## Why do vectors not get mixed up?

Each embedding model, each precision (8 bit, 32 bit) and each vector length is counted separately. That is why the file stores which one it was written with, and refuses to be opened with another. Changing it needs `reindex`.

## Why do users not get mixed up?

Each user works with their own view: candidate collection, word statistics, the graph and speaker names are computed only from their own messages. So another user's data does not enter the result or affect the ranking.

## How does deletion work?

The text of the message, its vector, the word index, its links, its old versions and the stored original are deleted together. When a message in the middle is deleted, the previous and next ones are linked to each other. Message numbers are not reused.

## Where is the language model?

It is not in any step. vB7 does not summarise or interpret conversations; it selects the original messages and gives them. This keeps recording cheap and avoids summarisation errors. In return, drawing conclusions, resolving contradictions and writing the answer are the job of your model.

## What happens in the background?

- At open, the caches are filled in the background (`warm_start`); and the links too when `ram_links` is on.
- Access records are written in batches, not at every question, when they build up or at the next write ([Usage](USAGE.md#speed-and-memory)).
