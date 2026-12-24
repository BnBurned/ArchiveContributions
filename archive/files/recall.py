"""Finding file evidence for a question and rendering it. Separate from the long-term graph on purpose.

Steps (`FileSearch.block`):
  1. The question refers to files? (words such as file, document, PDF, homework, photo, recording (another
     language: files/intent.py); or a file's name; "intent")
  2. Dates: the question's dates (archive/dates.py, plus a month name alone)
     resolve against `now`; files of that window get a soft boost, only with intent.
  3. Score: chunks by cosine to the question (text embedder) and tf-idf over the user's own chunks,
     pictures by CLIP cosine; gates keep unrelated questions from pulling files in.
  4. Budget: files may take at most SHARE of Limbo's budget (more with intent), at most
     PER_FILE chunks each; the unused part stays with the ordinary evidence.
  5. Rendering, one line per piece, in the style of the active pack. Everything that comes from a
     file or from a caller (name, note, speaker, text) is made one line and cannot start a new one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import numpy as np

from archive import datelang
from archive import dates as D
from archive.shorten import level, shorten
from archive.casefold import fold, tokens
from archive.embed import embed_queries
from archive.files import intent as intent_of
from archive.files.base import clean_line
from archive.files.store import FileRec, FileStore

SHARE = 0.30  # of Limbo's budget, without any sign that the question is about a file
SHARE_INTENT = 0.55  # with one: ordinary evidence keeps at least 45 %
PER_FILE = 4  # pieces of one file; 8 when the file is named or dated
PER_FILE_FOCUS = 8
MAX_PHOTOS = 3
SIM_MIN = 0.32  # cosine of a chunk to the question
# the same gate by the length of shortened gemma vectors: their cosines are higher
SIM_MIN_SIZES = {768: SIM_MIN, 512: 0.345, 256: 0.424, 128: 0.504}
# a question of another language seen to be about a file (files/intent.py) has no keyword score to help
# it and a detail stays below the gate: the file pieces nearest to it count, if not far below the gate
SEEN_SHARE = 0.6  # of the gate
SEEN_GAP = 0.06  # below the best piece
KEYWORD_MIN = 3.2  # tf-idf: one word found in one or two chunks is enough
REL_CUT = 0.55  # a piece must reach this fraction of the best score
DATE_BOOST = 0.15
NAME_BOOST = 0.25
NEIGHBOUR_CHARS = 140

FILE_WORDS = {  # exact, folded; other languages: files/intent.py
    "file", "files", "document", "documents", "doc", "docx", "pdf", "homework", "assignment", "attachment",
    "attached", "upload", "uploaded", "photo", "photos", "picture", "pictures", "image", "images", "screenshot",
    "scan", "recording", "recordings", "audio", "voice", "song", "songs", "music", "track", "transcript",
}
FILE_STEMS = ("attach", "upload")
PHOTO_WORDS = {"photo", "photos", "picture", "pictures", "image", "images", "screenshot"}
_FOLDED_FILE_WORDS = {fold(w) for w in FILE_WORDS}
_FOLDED_STEMS = tuple(fold(w) for w in FILE_STEMS)
_FOLDED_PHOTO = {fold(w) for w in PHOTO_WORDS}
_MON = {m: i + 1 for i, m in enumerate(D.MONTHS)}


def refers_to_file(q: str) -> bool:
    toks = tokens(q)
    return any(t in _FOLDED_FILE_WORDS or t.startswith(_FOLDED_STEMS) for t in toks)


def asks_photo(q: str) -> bool:
    return any(t in _FOLDED_PHOTO for t in tokens(q))


def name_match(q: str, recs: list[FileRec]) -> set[str]:
    """Ids of files whose name (with or without the extension) appears in the question."""
    fq = fold(q)
    out = set()
    for r in recs:
        full = fold(r.name)
        stem = fold(r.name.rsplit(".", 1)[0]) if "." in r.name else full
        if (len(full) >= 4 and full in fq) or (len(stem) >= 4 and re.search(rf"(?<!\w){re.escape(stem)}(?!\w)", fq)):
            out.add(r.fid)
    return out


def parse_now(now) -> datetime:
    if now is None:
        return datetime.now(UTC)
    if isinstance(now, datetime):
        return now if now.tzinfo else now.replace(tzinfo=UTC)
    if isinstance(now, date):
        return datetime(now.year, now.month, now.day, tzinfo=UTC)
    if isinstance(now, str):
        d = datetime.fromisoformat(now)
        return d if d.tzinfo else d.replace(tzinfo=UTC)
    raise TypeError(f"now must be a datetime, a date or an ISO string, not {type(now).__name__}")


def date_windows(q: str, now: datetime) -> list[tuple[date, date]]:
    """Day ranges the question points at, relative to `now`."""
    out: list[tuple[date, date]] = []
    for r in D.find(q, now):
        d = r.day
        if r.grain == D.DAY:
            out.append((d - timedelta(days=1), d + timedelta(days=1)))
        elif r.grain == D.WEEK:
            out.append((d - timedelta(days=4), d + timedelta(days=4)))
        elif r.grain == D.MONTH:
            nxt = (d.replace(day=28) + timedelta(days=4)).replace(day=1)
            out.append((d.replace(day=1), nxt - timedelta(days=1)))
        else:
            out.append((date(d.year, 1, 1), date(d.year, 12, 31)))
    covered = [(r.start, r.end) for r in D.find(q, now)]
    low = q.lower()
    for m in re.finditer(r"(?<!\w)(?:in|during|from|of)?\s*(" + "|".join(D.MONTHS) + r")(?!\s*\d)(?!\w)", low):
        if any(s <= m.start(1) < e for s, e in covered):
            continue
        out.append(_month_window(_MON[m.group(1)], now))
    for start, _, month, _ in datelang.months_and_years(q):  # month names of other languages
        if month and not any(s <= start < e for s, e in covered):
            out.append(_month_window(month, now))
    return out


def _month_window(month: int, now: datetime) -> tuple[date, date]:
    """The most recent month of that name that has started (this year or the last)."""
    y = now.year if month <= now.month else now.year - 1
    first = date(y, month, 1)
    nxt = (first.replace(day=28) + timedelta(days=4)).replace(day=1)
    return first, nxt - timedelta(days=1)


def file_day(rec: FileRec) -> date | None:
    try:
        return date.fromisoformat(rec.date[:10])
    except ValueError:
        return None


@dataclass
class Hit:
    rec: FileRec
    score: float
    kind: str  # "chunk" | "photo"
    proc: str = ""
    locator: str = ""
    text: str = ""
    ord: int = 0


@dataclass
class Block:
    text: str
    tokens: int
    hits: int


class FileSearch:
    """What one recall needs from the memory: the user's files and their text index, the text
    embedder, a token counter, session rows (for neighbouring turns) and the switches."""

    def __init__(self, fs: FileStore, user: str, embedder, counter, settings: dict, row, compact: bool,
                 photo_query=None) -> None:
        self.fs, self.user, self.embedder, self.counter = fs, user, embedder, counter
        self.s, self.row, self.compact = settings, row, compact
        self.photo_query = photo_query  # question -> CLIP text vector (only called when needed)

    # ----------------------------------------------------------- scoring
    def find(self, question: str, now: datetime) -> tuple[list[Hit], bool, bool]:
        """(hits best first, intent, focus): focus = a file is named or a date window matched files."""
        recs = {r.fid: r for r in self.fs.list(self.user)}
        if not recs:
            return [], False, False
        named = name_match(question, list(recs.values()))
        intent = refers_to_file(question) or bool(named)
        qvec, seen, self._asks_photo = None, False, asks_photo(question)
        if intent_of.usable(self.embedder, question):  # not English: the vector tells what the words cannot
            qvec = np.asarray(embed_queries(self.embedder, [question])[0], np.float32)
            seen, photo_asked = intent_of.judge(self.embedder, qvec)
            intent, self._asks_photo = intent or seen, self._asks_photo or photo_asked
        wins = date_windows(question, now) if intent else []
        in_win = {f for f, r in recs.items() if (d := file_day(r)) and any(a <= d <= b for a, b in wins)}
        focus = bool(named or in_win)
        hits: list[Hit] = []
        size = self.s.get("vector_size", 768)  # the length searched with
        ix = self.fs.text_index(self.user, size)
        if len(ix):
            kw = ix.keyword(question)
            sims = np.zeros(len(ix), np.float32)
            if ix.matrix is not None:
                q = qvec if qvec is not None else np.asarray(embed_queries(self.embedder, [question])[0], np.float32)
                if q.shape[0] > ix.matrix.shape[1] == size:
                    q = shorten(q, size)
                if q.shape[0] == ix.matrix.shape[1]:
                    sims = np.maximum(0.0, ix.matrix @ q) * ix.has_vec
            kwn = kw / kw.max() if kw.max() > 0 else kw
            score = 0.65 * sims + 0.35 * kwn
            gate = level(SIM_MIN_SIZES, size) if size < 768 else SIM_MIN
            ok = (sims >= gate) | (kw >= KEYWORD_MIN)
            near: set[tuple[str, int, str]] = set()
            if seen:
                content = np.array([p != "ref" and f in recs for p, f in zip(ix.proc, ix.fid, strict=True)])
                if content.any():
                    best = content & (sims >= SEEN_SHARE * gate) & (sims >= sims[content].max() - SEEN_GAP)
                    ok |= best
                    near = {(ix.fid[i], ix.ord[i], ix.proc[i]) for i in np.flatnonzero(best)}
            for i in range(len(ix)):
                fid = ix.fid[i]
                if fid not in recs:
                    continue
                boost = (NAME_BOOST if fid in named else 0.0) + (DATE_BOOST if fid in in_win else 0.0)
                if ix.proc[i] == "ref":  # a reference line is evidence only for a file question that matches its words
                    # its words are English, so a question seen by its vector may match by vector
                    if not (intent and (kw[i] >= KEYWORD_MIN or fid in named or fid in in_win or (seen and ok[i]))):
                        continue
                elif not (ok[i] or fid in named or fid in in_win):
                    continue
                if True:
                    hits.append(Hit(recs[fid], float(score[i]) + boost, "chunk", ix.proc[i], ix.loc[i], ix.text[i], ix.ord[i]))
            hits = self._gate(hits, named, in_win, near)
        hits += self._photos(question, recs, intent, in_win, named)
        hits.sort(key=lambda h: (-h.score, h.rec.fid, h.ord))
        return hits, intent, focus

    def _gate(self, hits: list[Hit], named: set[str], in_win: set[str], near: set) -> list[Hit]:
        if not hits:
            return hits
        best = max(h.score for h in hits)
        out = []
        for h in hits:
            forced = h.rec.fid in named or h.rec.fid in in_win
            # a piece nearest to the question stays: keywords only reach files of the question's language
            if h.score >= REL_CUT * best or forced or (h.rec.fid, h.ord, h.proc) in near:
                out.append(h)
        return out

    def _photos(self, question: str, recs: dict[str, FileRec], intent: bool, in_win: set[str], named: set[str]) -> list[Hit]:
        if not (self.s["files"] and self.s["files_photo"]) or self.photo_query is None:
            return []
        if not self.fs.has_images(self.user):
            return []
        from archive.files import photo

        fids, mat, _ = self.fs.image_index(self.user)
        if mat is None:
            return []
        sims = mat @ self.photo_query(question)
        floor = (photo.PHOTO_MIN_COS_ASKED if self._asks_photo
                 else photo.PHOTO_MIN_COS if intent else photo.PHOTO_MIN_COS_PLAIN)
        med = float(np.median(sims))
        out = []
        for k in np.argsort(-sims)[:MAX_PHOTOS]:
            f = fids[int(k)]
            if f not in recs:
                continue
            s = float(sims[k])
            bonus = (DATE_BOOST if f in in_win else 0.0) + (NAME_BOOST if f in named else 0.0)
            ok = s >= floor and (len(fids) < 3 or s - med >= photo.PHOTO_MARGIN)
            if ok or f in named:
                out.append(Hit(recs[f], 0.4 + (s - floor) * 4 + bonus, "photo", "photo", "image"))
        return out

    # ----------------------------------------------------------- rendering
    def _header(self, h: Hit) -> str:
        loc = f", {clean_line(h.locator, 40)}" if h.locator else ""
        return f"[file {h.rec.name}{loc} @ {h.rec.date[:10]}]"

    def _neighbours(self, rec: FileRec) -> list[str]:
        if not rec.sid:
            return []
        row = self.row(rec.sid)
        if row is None:
            return []
        pairs = list(zip(row["nums"], row["turns"], strict=True))
        before = [p for p in pairs if p[0] <= rec.after_num]
        after = [p for p in pairs if p[0] > rec.after_num]
        out = []
        if before:
            who, text = before[-1][1]
            out.append(f"previous message, {clean_line(who, 40)}: {clean_line(text, NEIGHBOUR_CHARS)}")
        if after:
            who, text = after[0][1]
            out.append(f"next message, {clean_line(who, 40)}: {clean_line(text, NEIGHBOUR_CHARS)}")
        return out

    def _reference_parts(self, h: Hit) -> list[str]:
        r = h.rec
        parts = [{"image": "image", "audio": "audio recording", "music": "music", "video": "video", "pdf": "PDF",
                  "docx": "document", "text": "text file"}.get(r.kind, "file")]
        if h.proc == "music" and h.text:
            parts.append(clean_line(h.text, 240))
        if r.note:
            parts.append("note: " + clean_line(r.note, 300))
        if r.speaker:
            parts.append("added by: " + clean_line(r.speaker, 60))
        return parts

    def render(self, hits: list[Hit]) -> list[str]:
        """Blocks (one per piece) in the active style."""
        out = []
        for h in hits:
            head = self._header(h)
            ref = h.kind == "photo" or h.proc in ("ref", "music") or not h.text
            if ref:
                body = self._reference_parts(h) + self._neighbours(h.rec)
            else:
                body = [clean_line(h.text, 1200)]
            if self.compact:
                out.append(head + " " + "; ".join(body))
            else:
                out.append(head + "".join("\n  " + b for b in body))
        return out

    # ------------------------------------------------------------- budget
    def block(self, question: str, now: datetime, limbo_tokens: int) -> Block | None:
        """The file part of an answer, or None when nothing qualifies."""
        hits, intent, focus = self.find(question, now)
        if not hits or limbo_tokens <= 0:
            return None
        cap = int(limbo_tokens * (SHARE_INTENT if intent else SHARE))
        per_file = PER_FILE_FOCUS if focus else PER_FILE
        count: dict[str, int] = {}
        photos = 0
        head = "# files\n" if self.compact else ""
        used = self.counter.count(head) if head else 0
        picked: list[Hit] = []
        content = {h.rec.fid for h in hits if h.kind == "chunk" and h.proc != "ref"}
        for h in hits:
            if count.get(h.rec.fid, 0) >= per_file:
                continue
            if h.rec.fid in content and (h.proc == "ref" or h.kind == "photo"):
                continue  # the file's own pieces already carry its reference line
            if h.kind == "photo":
                if photos >= MAX_PHOTOS:
                    continue
            text = self.render([h])[0]
            cost = self.counter.count(text + "\n")
            if used + cost > cap:
                continue
            picked.append(h)
            used += cost
            count[h.rec.fid] = count.get(h.rec.fid, 0) + 1
            photos += h.kind == "photo"
        if not picked:
            return None
        picked.sort(key=lambda h: (h.rec.date, h.rec.fid, h.ord))
        text = head + "\n".join(self.render(picked))
        return Block(text, self.counter.count(text + "\n"), len(picked))
