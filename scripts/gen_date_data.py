"""Write archive/date_data.json.gz, the date words of every language but English (archive/datelang.py).

    PYTHONPATH=<Babel>:. python scripts/gen_date_data.py          # macOS: needs the system ICU

Sources: Babel's copy of the Unicode CLDR (month and weekday names, "N units ago / in N units" with
their plural forms, written date patterns) and macOS' libicucore (yesterday, last week, last Friday
..., and spelled-out numbers). Babel is needed here only, never by Archive. The small hand tables
below hold what the CLDR has no data for: function words that show a text's language, and words
next to which a date word means something else.
"""

from __future__ import annotations

import ctypes as C
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

from babel import Locale, localedata

from archive.datelang import fold, script_of, tokenize

OUT = Path(__file__).resolve().parent.parent / "archive" / "date_data.json.gz"

# Function words of a language: with one of them in a Latin-script text the language is known.
MARKS = {
    "de": "der die das und ich ist nicht mit ein eine wir auch auf zu den habe war bin es dem sie noch nach aber dann im am mir mich wann wo wie wer warum haben wird wurde sind",
    "nl": "de het een en ik is niet met we ook op van te heb was ben dat die je maar naar hij zijn mijn er wanneer waar hoe wie waarom hebben wat",
    "fr": "le la les et je est pas avec un une nous aussi sur de des ai était suis ce que qui il elle mon ma dans pour quand quoi où comment pourquoi avons",
    "es": "el la los las y yo es no con un una nosotros también en de he estaba estoy que por para mi me fue pero qué cuándo dónde cómo quién hemos hicimos",
    "it": "il lo la gli le e io è non con un una noi anche su di ho era sono che per mi ma nel della cosa quando dove come chi abbiamo",
    "pt": "o a os as e eu é não com um uma nós também em de estava estou que por para meu minha foi mas do da quando onde como quem fizemos temos",
    "pl": "i w nie na z się że to jest do ja my też był byłem byłam jestem ale co po od mój moja mnie kiedy gdzie jak kto dlaczego",
    "sv": "och jag är inte med en ett vi också på att det som har var till av för min mitt men vad när hur vem",
    "fi": "ja minä en ei on olen oli että se hän me te myös mutta kun niin kanssa minun sitten mitä mikä milloin missä miten kuka",
    "tr": "bir ve bu ben sen biz için ile ama çok daha gibi de da mi mı mu mü değil var yok şu benim senin ki ne nasıl neden hangi kim nerede zaman miydi",
    "vi": "tôi là và có không của một những được đã đang sẽ với cho này đó rất cũng bạn mình gì khi nào đâu ai",
    "id": "saya aku dan yang di ke dari ini itu tidak dengan untuk sudah akan ada kami kita juga tapi pergi apa kapan bagaimana siapa",
    "sw": "na ya wa ni kwa mimi sisi yangu lakini hii hiyo nilikuwa tulikuwa nina kwenda pia sana nini lini wapi vipi nani",
    "da": "og jeg er ikke med en et vi også på at det som har var til af for min mit men hvad hvornår hvor hvem",
    "nb": "og jeg er ikke med en et vi også på at det som har var til av for min mitt men hva når hvor hvem",
    "cs": "a i v ne na s se že to je do já my také byl byla jsem ale co po od můj moje kdy kde jak kdo",
    "sk": "a i v nie na s sa že to je do ja my tiež bol bola som ale čo po od môj moja kedy kde ako kto",
    "ro": "și şi eu nu cu un o noi de în pe la am fost sunt că care dar pentru meu mea ce când unde cum cine",
    "hu": "és én nem egy az hogy is volt vagyok de mert meg van mi ez azt mikor hol hogyan ki",
    "hr": "i u ne na s se da to je do ja mi također bio bila sam ali što po od moj moja kada gdje kako tko",
    "ca": "el la els les i jo és no amb un una nosaltres també en de vaig estava que per però meu meva què quan on com qui",
    "ms": "saya aku dan yang di ke dari ini itu tidak dengan untuk sudah akan ada kami kita juga tetapi apa bila bagaimana siapa",
    "ru": "и в не на я мы что это был была было но с по у же мне меня мой моя они он она когда где как кто",
    "uk": "і й в не на я ми що це був була було але з по у мені мене мій моя вони він вона коли де як хто",
    "bg": "и в не на аз ние че това беше бях но с по у ми мен мой моя те той тя се е",
    "sr": "и у не на ја ми да то је био била сам али са по од мој моја они он она се",
    "mk": "и во не на јас ние дека тоа беше бев но со по од мој моја тие тој таа се е",
    "be": "і ў не на я мы што гэта быў была але з па у мне мяне мой мая яны ён яна",
    "ar": "من في على أن إلى هذا هذه مع كان كانت أنا نحن لا لم قد ما التي الذي",
    "fa": "در از که این را است با من ما به آن بود شد هم نه برای یک",
    "ur": "ہے کا کی کے میں اور سے نے کو پر یہ وہ تھا تھی ہم نہیں",
    "hi": "है में का की के और से ने को पर यह वह था थी हम मैं नहीं मैंने",
    "mr": "आहे आणि मी आम्ही होते होतो हे तो ती नाही च्या ला मला",
    "ne": "छ थियो म हामी यो त्यो छैन लाई बाट मा को का की",
}
# Words written before a year or a month that show it is one ("im Jahr 2023", "en 2023").
YEAR_BEFORE = {
    "de": "im jahr in", "nl": "in jaar", "fr": "en année", "es": "en año", "it": "nel anno in",
    "pt": "em ano", "pl": "w roku", "ru": "в году", "uk": "у в році", "tr": "yılında", "ar": "في عام سنة",
    "he": "בשנת שנת ב", "fa": "در سال", "hi": "साल वर्ष", "bn": "সালে সাল", "th": "ปี", "vi": "năm",
    "id": "tahun pada di", "sv": "i år", "da": "i år", "nb": "i år", "fi": "vuonna", "el": "το έτος",
    "sw": "mwaka",
}
YEAR_AFTER = {
    "tr": "yılında yılı yılının yılindaki yılındaki", "zh": "年", "ja": "年", "ko": "년", "hi": "में",
    "bn": "সালে", "ru": "году года", "uk": "році року", "pl": "roku", "hu": "ban ben",
}
# Month names that are also everyday words: they need a year or a word of YEAR_BEFORE.
AMBIGUOUS_MONTHS = {"tr": "ocak ekim aralık mart", "fr": "mars", "sv": "mars", "de": "may"}
# word -> (words before it, words after it) with which it is not the date word (CJK: single characters).
BLOCK = {
    # "morning", not "tomorrow"
    "morgen": ("guten jeden am der den ein einen einem frühen de een goede elke in s heute gestern frühen "
               "schönen nächsten diesen", ""),
    "mañana": ("la una por de esta toda cada en las buena muy media", ""),
    "manhã": ("a uma de pela da esta toda cada na", ""),
    "demà": ("el un bon al cada aquest", ""),
    # Chinese and Japanese: the two characters belong to their neighbours
    "前天": ("以 目 之 面 提 当 當 眼 从 從 大 驾 駕 空 生 先 事 战 戰 学 學 午 饭 飯 睡", "天"),
    "后天": ("的 以 之 然 最 今 落 午 先 稍 随 隨 背 前 雨 节 節", "的 性"),
    "後天": ("的 以 之 然 最 今 落 午 先 稍 随 隨 背 前 雨 節", "的 性"),
    "明天": ("说 說 证 證 发 發 透 聪 聰 文 光 黎 清 鲜 鮮 声 聲 申 阐 闡 表 指 标 標 照 神 克 王 李 张 陈 陳 刘", ""),
    "上周": ("以 马 馬 路 身 晚 楼 樓 之 早", "围 圍 岁 歲 期 全"),
    "下周": ("楼 樓 眼 底 天 之 四 天", "围 圍 全"),
    "本周": ("基 版 根 剧 劇 资 資 书 書", "围 圍 岁 歲"),
    "去年": ("过 過 失 死 老 逝 故 回", "龄 齡"),
    "明年": ("说 說 证 證 发 發 透 聪 聰 文 光 黎 清 鲜 鮮 声 聲 表 指 标 標 照", ""),
    "今年": ("至 如 古 当 當", ""),
    "今天": ("古 当 當", "下 气 氣"),
    "明日": ("説 説 証 発 透 聡 文 光 黎 清 鮮 声 表 指 照 松", "香 菜"),
    "今日": ("古", ""),
    # Thai: "these days"
    "วันนี้": ("ก ุ", ""),
}
# Extra number words the CLDR spells differently in running text.
NUMBERS = {"zh": {"两": 2, "兩": 2}, "ja": {"数": None}, "de": {"einem": 1, "einer": 1, "eine": 1, "einen": 1},
           "fr": {"une": 1}, "es": {"una": 1, "un": 1}, "pt": {"uma": 1, "um": 1}, "it": {"un": 1, "una": 1},
           "nl": {"een": 1}, "tr": {"bir": 1}, "ru": {"неделю": None}}
ICU_EXTRA = {"zh": ["zh_Hant"], "pt": ["pt_PT"], "es": ["es_MX", "es_US"], "sr": ["sr_Latn"], "uz": ["uz_Cyrl"]}
SKIP = {"en", "root", "und", "en_US_POSIX"}
UNITS = {"day": "d", "week": "w", "month": "m", "year": "y"}
ICU_UNITS = {"y": 0, "m": 2, "w": 3, "d": 4}
BIDI = re.compile("[\u200b\u200e\u200f\u061c\u2066-\u2069]")

_icu = C.CDLL("/usr/lib/libicucore.dylib")
_icu.ureldatefmt_open.restype = C.c_void_p
_icu.unum_open.restype = C.c_void_p
_icu.ures_open.restype = C.c_void_p


def clean(s: str) -> str:
    return BIDI.sub("", s).replace("\u00a0", " ").replace("\u202f", " ").strip()


def key(s: str) -> str:
    """The phrase as the matcher sees it: folded tokens joined by one space."""
    return " ".join(fold(t) for t, _, _ in tokenize(clean(s)))


def _u(buf, n: int) -> str:
    return bytes(buf)[: 2 * n].decode("utf-16-le")


class Rel:
    """Relative phrases of one ICU locale; None when the ICU has no data of its own for it."""

    def __init__(self, loc: str) -> None:
        self.fmts = []
        err = C.c_int(0)
        _icu.ures_open(None, loc.encode(), C.byref(err))
        if err.value > 0 or err.value == -127:  # U_USING_DEFAULT_WARNING: nothing of this language
            return
        for style in (0, 1):  # long, short
            err = C.c_int(0)
            f = _icu.ureldatefmt_open(loc.encode(), None, style, 256, C.byref(err))
            if err.value > 0:
                continue
            self.fmts.append(C.c_void_p(f))

    def get(self, f, off: int, unit: int, numeric: bool = False) -> str | None:
        buf, err = (C.c_uint16 * 200)(), C.c_int(0)
        fn = _icu.ureldatefmt_formatNumeric if numeric else _icu.ureldatefmt_format
        n = fn(f, C.c_double(off), unit, buf, 200, C.byref(err))
        return clean(_u(buf, n)) if err.value <= 0 else None


def spelled(loc: str) -> list[tuple[str, int]]:
    """(word, value) of the cardinal numbers, every gender and case ruleset; big numbers as value -1."""
    err = C.c_int(0)
    f = _icu.unum_open(5, None, 0, loc.encode(), None, C.byref(err))  # UNUM_SPELLOUT
    if err.value > 0 or not f:
        return []
    f = C.c_void_p(f)
    buf = (C.c_uint16 * 4000)()
    e = C.c_int(0)
    n = _icu.unum_getTextAttribute(f, 7, buf, 4000, C.byref(e))  # UNUM_PUBLIC_RULESETS
    rules = [r for r in _u(buf, n).split(";") if "cardinal" in r] or [None]
    out = []
    for rule in rules:
        if rule:
            name = (C.c_uint16 * (len(rule) + 1))(*[ord(c) for c in rule])
            _icu.unum_setTextAttribute(f, 6, name, len(rule), C.byref(C.c_int(0)))  # DEFAULT_RULESET
        for v in [*range(1, 100), 100, 1000, 1_000_000]:
            b, e = (C.c_uint16 * 200)(), C.c_int(0)
            n = _icu.unum_format(f, v, b, 200, None, C.byref(e))
            word = clean(_u(b, n).replace("\u00ad", ""))
            if e.value <= 0 and word and not any(c.isdigit() for c in word):
                out.append((word, v if v <= 99 else -1))
    return out


def variants(lang: str, ids: list[str]) -> list[Locale]:
    out = []
    for i in ids:
        if i == lang or i.startswith(lang + "_"):
            out.append(Locale.parse(i))
    out.sort(key=lambda x: str(x) != lang)
    return out


def get(d, *path):
    for p in path:
        try:
            d = d[p]
        except (KeyError, TypeError):
            return None
    return d


def templates(pattern: str) -> str | None:
    """A CLDR date pattern as matcher tokens: D day, M month name, N month number, Y year."""
    out = []
    for m in re.finditer(r"'([^']*)'|(d+)|(M{3,}|L{3,})|(M{1,2}|L{1,2})|(y+)|(G+|E+|c+)|([^dMLyGEc']+)", clean(pattern)):
        lit, d, name, num, y, skip, other = m.groups()
        if d:
            out.append("D")
        elif name:
            out.append("M")
        elif num:
            out.append("N")
        elif y:
            out.append("Y")
        elif lit or other:
            out += [fold(t) for t, _, _ in tokenize(lit or other)]
    while out and out[0] not in "DMNY":
        out.pop(0)
    if not {"D", "Y"} <= set(out) or not ({"M", "N"} & set(out)):
        return None
    if "N" in out:  # an all-numeric order says nothing: only with words between (5月, 5월)
        if not all(t in out and out.index(t) + 1 < len(out) and out[out.index(t) + 1] not in "DMNY."
                   and out[out.index(t) + 1][0].isalpha() for t in ("N", "D", "Y")):
            return None
    return " ".join(out)


def build() -> dict:
    ids = localedata.locale_identifiers()
    langs = sorted({i.split("_")[0] for i in ids} - SKIP)
    root_past = dict(get(Locale.parse("root")._data["date_fields"], "day", "past") or {})
    english = set()
    en = Rel("en")
    for f in en.fmts:
        for unit in ICU_UNITS:
            english |= {key(en.get(f, n, ICU_UNITS[unit]) or "") for n in (-2, -1, 0, 1, 2)}
    phr: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))  # key -> code -> langs
    mon: dict[str, dict[int, set]] = defaultdict(lambda: defaultdict(set))
    abbr: dict[str, dict[int, set]] = defaultdict(lambda: defaultdict(set))
    wday: dict[str, dict[int, set]] = defaultdict(lambda: defaultdict(set))
    num: dict[str, dict[int, set]] = defaultdict(lambda: defaultdict(set))
    fmts: dict[str, set] = defaultdict(set)
    scripts: dict[str, str] = {}
    for loc in variants("en", ids):  # "in 2 weeks" is English whoever else writes it so
        for field in UNITS:
            for style in ("", "-short", "-narrow"):
                for direction in ("past", "future"):
                    for text in dict(get(loc._data["date_fields"], field + style, direction) or {}).values():
                        english.add(key(clean(text).replace("{0}", " 7 ")).replace("7", "#"))
    used = []
    for lang in langs:
        locs = variants(lang, ids)
        if not locs:
            continue
        main = locs[0]
        past = dict(get(main._data["date_fields"], "day", "past") or {})
        if not past or past == root_past:
            continue
        rel: dict[str, set] = defaultdict(set)  # key -> codes
        month_names = set()
        sample = ""
        for loc in locs:
            data = loc._data
            if get(data["date_fields"], "day", "past") == root_past:
                continue
            for field, u in UNITS.items():
                for style in ("", "-short"):
                    for direction, sign in (("past", "<"), ("future", ">")):
                        forms = get(data["date_fields"], field + style, direction)
                        for cat, text in dict(forms or {}).items():
                            text = clean(text)
                            if text.startswith(("+", "-", "\u2212")):
                                continue
                            if "{0}" in text:
                                k = key(text.replace("{0}", " 7 ")).replace("7", "#")
                                if len(k.split()) > 1:
                                    rel[k].add(f"{u}{sign}#")
                            else:  # the plural form says the number itself (Arabic dual)
                                v = {"zero": 0, "one": 1, "two": 2}.get(cat)
                                if v:
                                    rel[key(text)].add(f"{u}{sign}{v}")
            for context in ("format", "stand-alone"):
                for i, name in dict(data["months"][context]["wide"]).items():
                    k = key(name)
                    if k and not k.startswith("m0") and not k[0].isdigit():
                        mon[k][i].add(lang)
                        month_names.add(k)
                        sample += name
                for i, name in dict(data["months"][context]["abbreviated"]).items():
                    k = key(name).rstrip(" .")
                    if k and len(k) > 1 and k not in month_names and not k.startswith("m0") and not k[0].isdigit():
                        abbr[k][i].add(lang)
                for width in ("wide", "abbreviated"):
                    for i, name in dict(data["days"][context][width]).items():
                        k = key(name).rstrip(" .")
                        if len(k) > 1:
                            wday[k][i].add(lang)
            for width in ("long", "full", "medium"):
                t = templates(data["date_formats"][width].pattern)
                # months that are a number and a word (5월): the number and that word, apart
                may = re.fullmatch(r"5 ?(\D+)", clean(data["months"]["format"]["wide"][5]))
                if t and may:
                    t = templates(data["date_formats"][width].pattern.replace("MMMM", f"M'{may.group(1)}'"))
                if t:
                    fmts[lang].add(t)
        for loc in [lang, *ICU_EXTRA.get(lang, [])]:
            r = Rel(loc)
            for f in r.fmts:
                day_words = {}
                for u, iu in ICU_UNITS.items():
                    for n in (-2, -1, 0, 1, 2):
                        text, plain = r.get(f, n, iu), r.get(f, n, iu, True)
                        if not text or (text == plain and n):
                            continue
                        k = key(text)
                        if any(c.isdigit() for c in k):
                            continue
                        rel[k].add(f"{u}{n:+d}")
                        if u == "d":
                            day_words[n] = k
                        sample += text
                # "yesterday" and "tomorrow" share a word (Hindi कल): neither can be read
                for n in (1, 2):
                    a, b = day_words.get(-n), day_words.get(n)
                    if a and b and (f" {a} " in f" {b} " or f" {b} " in f" {a} "):
                        short = min(a, b, key=len)
                        rel[short] = {"?"}
                weeks = {n: key(r.get(f, n, ICU_UNITS["w"]) or "") for n in (-1, 0, 1)}
                for wd in range(7):  # ICU: 8 = Sunday
                    for n in (-1, 0, 1):
                        unit = 8 + (wd + 1) % 7
                        text = r.get(f, n, unit)
                        if not text or any(c.isdigit() for c in text):
                            continue
                        k = key(text)
                        if k in wday or len(k) < 2:  # "this Friday" said as the bare weekday
                            continue
                        core = weeks[n].split()
                        # "last week's Friday" (上周五) is the calendar week, "last Friday" the latest one
                        cal = bool(core) and (k.startswith(weeks[n][:2]) if script_of(k) == "Hani"
                                              else any(len(c) > 3 and c in k.split() for c in core[1:]))
                        rel[k].add(f"{'c' if cal else 'W'}{wd}{n:+d}")
        for k, codes in rel.items():
            if not k or k in english:
                continue
            if len(codes) > 1:
                codes = {"?"}  # one phrase, two meanings in this language
            for c in codes:
                phr[k][c].add(lang)
        for word, v in spelled(lang) + [(w, v) for w, v in NUMBERS.get(lang, {}).items() if v]:
            num[key(word)][v].add(lang)
        scripts[lang] = script_of(sample) or script_of("".join(month_names))
        used.append(lang)

    def pack(table):
        return {k: [[" ".join(sorted(ls)), v] for v, ls in sorted(d.items(), key=str)] for k, d in sorted(table.items())}

    return {
        "langs": {x: scripts[x] for x in used},
        "phr": pack(phr), "mon": pack(mon), "abbr": pack(abbr), "wday": pack(wday), "num": pack(num),
        "fmt": {x: sorted(fmts[x]) for x in used if fmts[x]},
        "marks": {x: key(v) for x, v in MARKS.items()},
        "year_before": {x: key(v) for x, v in YEAR_BEFORE.items()},
        "year_after": {x: key(v) for x, v in YEAR_AFTER.items()},
        "ambiguous_months": {x: key(v) for x, v in AMBIGUOUS_MONTHS.items()},
        "block": {key(k): [key(a), key(b)] for k, (a, b) in BLOCK.items()},
    }


def main() -> None:
    data = build()
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    with open(OUT, "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as z:
        z.write(raw)
    print(f"{len(data['langs'])} languages, {len(data['phr'])} phrases, {len(raw)} bytes, {OUT.stat().st_size} packed")


if __name__ == "__main__":
    main()
