"""Which encoding a text file without a byte order mark and not in UTF-8 has.

A legacy code page cannot be read off the bytes: each candidate is decoded and judged by how much the
result looks like writing (frequent letters of a script, one language's accented letters)."""

from __future__ import annotations

import codecs
import re

SAMPLE = 65536
_WORD = re.compile(rb"[A-Za-z\x80-\xff]+")
_HIGH, _ASCII = re.compile(rb"[\xc0-\xff]"), re.compile(rb"[A-Za-z]")

# multi-byte: (codec, characters frequent in the language, share of the non-ASCII ones needed)
_CJK = (
    ("gb18030", "的一是在不了有和人这中大为上个国我以要他时来用们到作地于出就分对成会可主发年动同工也能下过，。、：“”", 0.2),
    ("big5", "的一是在不了有和人這中大為上個國我以要他時來用們到作地於出就分對成會可主發年動同工也能下過，。、：「」", 0.2),
    ("cp932", "".join(map(chr, range(0x3041, 0x30FF))), 0.25),
    ("euc_jp", "".join(map(chr, range(0x3041, 0x30FF))), 0.25),
    ("cp949", "이다는의에하고지한을가서로기리사자대아수인니나시그도은습었", 0.2),
)
# one byte per letter, another script than Latin: the most frequent letters
_SCRIPTS = (
    ("cp1251", "оеаинтсрвлкміяы"),
    ("cp1256", "اليمونتبرهكدیعة"),
    ("cp1253", "αοιετνσρκυπμίάέόή"),
    ("cp1255", "יוהלאבמתרשםנ"),
    ("cp874", "านรอเกัมดิ่้ีวงย"),
)
# Latin code pages: the accented letters of one language each (first of equals wins)
_LATIN = (
    ("cp1252", ("éèêàâçîïôûùëœ", "äöüß", "áéíóúñü", "ãõáéíóúâêôàç", "àèéìòù", "åäöæøé")),
    ("cp1254", ("çğışöüâîû",)),
    ("cp1250", ("ąćęłńóśźż", "áčďéěíňóřšťúůýž", "áéíóöőúüű", "čćžšđ", "ăâîşţ", "áäčďéíĺľňóôŕšťúýž")),
)
_PUNCTUATION = set("‘’‚“”„–—…•€£°§«»‹›·×÷±²½¼¾©®™µ¿¡ºª\xa0\xad")


def decode(raw: bytes, codec: str, whole: bool, errors: str = "strict") -> str:
    """`whole`: the bytes end where the file ends (else a cut last character is left out)."""
    return codecs.getincrementaldecoder(codec)(errors).decode(raw, whole)


def _cjk(raw: bytes) -> tuple[float, str]:
    best = (0.0, "")
    for codec, common, need in _CJK:
        try:
            high = [c for c in decode(raw, codec, False) if ord(c) > 127]
        except UnicodeDecodeError:
            continue
        share = sum(c in common for c in high) / max(len(high), 1)
        if len(high) >= 2 and share >= need and share / need > best[0]:
            best = (share / need, codec)
    return best


def _latin(raw: bytes) -> tuple[str, bool]:
    best: tuple[float, str, float] = (float("-inf"), "cp1252", 0.0)
    for codec, profiles in _LATIN:
        high = [c.lower() if c != "İ" else c for c in decode(raw, codec, False, "replace") if ord(c) > 127]
        high = [c for c in high if c not in _PUNCTUATION]
        if not high:
            return "cp1252", True
        for letters in profiles:
            hit = sum(c in letters or (c == "İ" and "ı" in letters) for c in high)
            score = 2 * hit - len(high)
            if score > best[0]:
                best = (score, codec, hit / len(high))
    return best[1], best[2] >= 0.8


def guess(raw: bytes, whole: bool = True) -> tuple[str, bool]:
    """(codec, sure) for bytes that are not UTF-8."""
    sample, whole = raw[:SAMPLE], whole and len(raw) <= SAMPLE
    zeros = [sample[k::2].count(0) / max(len(sample[k::2]), 1) for k in (0, 1)]
    if max(zeros) > 0.2 and min(zeros) < 0.05:
        return ("utf-16-be" if zeros[0] > zeros[1] else "utf-16-le"), True
    share, codec = _cjk(sample)
    if codec:
        return codec, share >= 1.2
    # words with accented Latin letters have ASCII letters too; words of other scripts have none
    words = [w for w in _WORD.findall(sample) if _HIGH.search(w)]
    if not words or sum(_ASCII.search(w) is not None for w in words) >= len(words) / 2:
        return _latin(sample)
    scores = []
    for codec, common in _SCRIPTS:
        chars = [c.lower() for c in decode(sample, codec, False, "replace") if ord(c) > 127 and c not in _PUNCTUATION]
        scores.append((sum(c in common for c in chars) / max(len(chars), 1), codec))
    scores.sort(key=lambda x: -x[0])
    if scores[0][0] < 0.35:
        return _latin(sample)[0], False
    return scores[0][1], scores[0][0] >= 0.5 and scores[0][0] - scores[1][0] >= 0.1
