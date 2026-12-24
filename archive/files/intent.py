"""Is a question about a file or a photo, when it is not written in English?

English questions are decided by the word lists of `files/recall.py`. For other languages the
question's vector is compared with a few English sentences: EmbeddingGemma places a sentence near
its translations. Only with that model; with other embedders only file names count."""

from __future__ import annotations

import re

import numpy as np

from archive.embed import embed_queries

# the sentences come in pairs of one topic, "the file says" against "I said": the topic then cancels out
# and what is left is whether a file is asked about
_TOPICS = ("pets", "money", "a date", "food", "health", "travel", "the rules", "work", "school", "the car")
FILE = ("What is in the file I uploaded?", "What does the document say?", "What did the PDF I attached contain?",
        "What was in my homework file?", "What is said in the recording?", "Summarize the attachment.",
        "Which song did I send you?",
        *(f"What does the file say about {t}?" for t in _TOPICS),
        "According to the document, how much is it?", "According to the file, when is it?", "In the contract, is it allowed?",
        "Does the certificate cover it?", "In the recipe, how much do I need?", "What time does the timetable say?")
PHOTO = ("Show me the photo.", "What is in the picture?", "What can be seen in the image I sent?")
OTHER = ("What is my dog's name?", "When did I go to the dentist?", "What did I want to cook?", "Where are we going?",
         "What did she say about her job?", "What did I tell you about my family?", "Which book did he recommend?",
         "What is my favourite song?",
         *(f"What did I say about {t}?" for t in _TOPICS),
         "How much did I pay?", "When did it happen?", "Am I allowed to do that?", "Did it rain?", "How much did I eat?",
         "What time did I wake up?", "What did my dog do?", "Who called me yesterday?", "Recommend me a film.",
         "How do you grow plants?", "What is the book about?", "How was dinner?", "Why am I annoyed with my neighbour?")
NEAREST = 2  # a question is compared with its nearest sentences of a group (their mean)
MARGIN = 0.01  # how much nearer it must be to the file sentences than to the ordinary ones

_ENGLISH = re.compile(r"(?<!\w)(?:the|what|my|did|when|where|who|which|how|does|your|about|are|you|tell)(?!\w)", re.I)


def _unit(embedder, texts) -> np.ndarray:
    v = np.asarray(embed_queries(embedder, list(texts)), np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def usable(embedder, question: str) -> bool:
    return str(getattr(embedder, "embedder_id", "")).startswith("embeddinggemma") and not _ENGLISH.search(question)


def judge(embedder, qvec: np.ndarray) -> tuple[bool, bool]:
    """(about a file or a photo, about a photo) from the question's full-size vector."""
    anchors = getattr(embedder, "_file_anchors", None)
    if anchors is None:
        anchors = embedder._file_anchors = tuple(_unit(embedder, t) for t in (FILE, PHOTO, OTHER))
    v = np.asarray(qvec, np.float32)
    v = v / max(float(np.linalg.norm(v)), 1e-9)
    file, photo, other = (float(np.sort(a @ v)[-NEAREST:].mean()) for a in anchors)
    return max(file, photo) - other > MARGIN, photo - other > MARGIN and photo > file
