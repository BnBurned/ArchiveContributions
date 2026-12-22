"""Outdated facts (vB4.3 part C, switch `updates`): "(daha yeni bilgi var: YYYY-MM-DD)".

No language model. A turn is searched for statements of a changeable personal fact by the
speaker about themselves (patterns in English and Turkish): home, address, workplace,
occupation, school, phone, email, relationship status, a pet's name, the date or time of a
named event. Two statements belong together only when speaker, attribute and (for phones, emails,
events, pets) the qualifier are the same; the older one is marked when a later day has a
statement with another value. Wording similarity is never used.

The marks are a pure function of the stored sessions (user view, turn text, session date). They
are not stored: an index is built from the session table the first time it is needed after a
change (`UpdateIndex.refresh`, per session only the ones whose revision changed), so edit,
forget, reindex, out-of-order dates and turns added later cannot leave a stale mark, and a
file written before the switch existed works as soon as it is turned on.

When unsure nothing is marked: questions, quotations, plans, hypotheticals, negations,
past tense about the past, other people as subject and values that can both be true (a second
job, a second pet) give no statement.

Rendering helpers (used by Limbo only when `Limbo.updates` is set) are at the end of the module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any
from datetime import date, datetime

from archive import dates as _dates

TAG_TR = "(daha yeni bilgi var: {d})"
TAG_EN = "(newer information exists: {d})"
_FORGED = re.compile(r"\((daha yeni bilgi var|newer information exists):", re.I)
SINGLE_ATTRS = {"home", "address", "phone", "email", "status"}  # one value at a time: a plain statement is enough
MAX_BACK_DAYS = 45  # "a month ago" style words move a statement's day back at most this far


# ====================================================================== claims
@dataclass(frozen=True)
class Claim:
    attr: str  # "home", "workplace", "phone:main", "event:dentist appointment", ...
    value: str | None  # normalised; None = a change without a value ("I switched jobs")
    kind: str  # "state" | "change" | "retract"
    back: int = 0  # the statement refers to this many days before the turn's day
    weak: bool = False  # ambiguous pattern: may mark an older statement but is never marked itself
    sent: str = ""  # the sentence it came from (to find the part of a long turn)


def _tr_lower(s: str) -> str:
    return s.replace("İ", "i").replace("I", "ı").lower()


def _norm_value(v: str) -> str:
    v = re.sub(r"['’]s?\b", "", v.strip(" .,!;:")).lower()
    v = re.sub(r"^(?:the|a|an)\s+", "", v)
    return re.sub(r"\s+", " ", v)


def _digits(v: str) -> str:
    return re.sub(r"\D", "", v)


def _alnum(v: str) -> str:
    return re.sub(r"[^\w@.+-]", "", v.lower()).strip(".")


# ------------------------------------------------------------ blockers
_HEDGE_EN = re.compile(
    r"\b(?:might|maybe|perhaps|possibly|may|could|would|should|if|unless|wish|hope|hoping|plan|plans|planning|"
    r"planned|going to|gonna|will|want|wants|wanna|wanted|thinking|considering|consider|dream|dreaming|someday|"
    r"soon|probably|supposed|applying|applied|apply|interested|looking for|looking to|tempted|used to|ever|"
    r"never|whether|rumou?r|joke|kidding|jk|lol|about to|intend|intending|proposed|if only)\b|'ll\b|'d\b",
    re.I)
_PRE_EN = re.compile(
    r"\b(?:said|says|say|told|tells|tell|think|thinks|thought|believe|believes|heard|hear|know|knows|knew|"
    r"asked|asks|ask|wonder|whether|that|because|when|while|although|though|until|imagine|suppose|pretend|"
    r"guess|assume|he|she|they|him|her|them|his|their|someone|everyone|people|apparently|supposedly|"
    r"reportedly|article|according|quote|quoted|forgot|remember|remembered)\b", re.I)
_QUESTION_EN = re.compile(
    r"^\s*(?:do|does|did|are|is|am|was|were|have|has|had|can|could|will|would|should|what|where|when|who|why|how|which)\b",
    re.I)
_MULTI_EN = re.compile(
    r"\b(?:also|too|as well|second|another|other|both|part[- ]time|(?:on|at|during) (?:the )?weekends?|on the side|besides|additionally|"
    r"in addition|plus|either|alongside|freelanc\w*|sometimes|occasionally|visiting|visit|vacation|holiday)\b", re.I)
_PAST_EN = re.compile(
    r"\b(?:(?:months?|years?|decades?)\s+ago|in\s+(?:19|20)\d\d|when i was|as a (?:kid|child|teen|teenager)|"
    r"back in|last year|in college|growing up|years|childhood)\b", re.I)

_HEDGE_TR = re.compile(
    r"(?<!\w)(?:belki|galiba|sanırım|herhalde|muhtemelen|olabilir|keşke|eğer|şayet|istiyorum|istiyoruz|istiyordum|"
    r"düşünüyorum|düşünüyoruz|planlıyorum|planlıyoruz|umuyorum|umarım|hayal|dedi|dediler|diyor|söyledi|söylüyor|"
    r"sanıyor|zannediyor|eskiden|önceden|çocukken|küçükken|bir zamanlar|olursa|olsa|rüya|şaka)(?!\w)"
    r"|\w+(?:acağ|eceğ|acak|ecek|malı|meli|sam|sem|mayı|meyi|mağı|meği)\w*", re.I)
_PRE_TR = re.compile(r"(?<!\w)(?:dedi|dediler|diyor|söyledi|söylüyor|sanıyor|zannediyor|biliyor|çünkü|eğer|ki|"
                     r"o|onlar|annem|babam|kardeşim|ablam|abim|arkadaşım|eşim|sevgilim|komşum|müdürüm)(?!\w)", re.I)
_QUESTION_TR = re.compile(
    r"(?<!\w)(?:m[ıiuü]|m[ıiuü]s[ıiuü]n|m[ıiuü]s[ıiuü]n[ıiuü]z|m[ıiuü]y[ıiuü]m|m[ıiuü]y[ıiuü]z|m[ıiuü]yd[ıiuü]|"
    r"nerede|nereye|nereden|neden|nasıl|hangi|kim|ne zaman|niçin|kaç)(?!\w)", re.I)
_MULTI_TR = re.compile(
    r"(?<![\w'’])(?:da|de)(?![\w'’])|(?<!\w)(?:ayrıca|aynı zamanda|bir de|hem|ikinci|diğer|yarı zamanlı|"
    r"part[- ]time|hafta sonları|ek olarak|başka)(?!\w)", re.I)
_PAST_TR = re.compile(r"(?:(?:ay|yıl|sene)\s+önce|(?:19|20)\d\d|geçen (?:yıl|sene)|lisedeyken|üniversitedeyken)", re.I)

_CUE_EN = re.compile(r"\b(?:now|no longer|anymore|recently|newly|new|finally|updated?)\b", re.I)
_CUE_TR = re.compile(r"(?<!\w)(?:artık|yeni)(?!\w)", re.I)

# --------------------------------------------------------- value shapes
_CAP = r"[A-Z][\w&'’.\-]*"
V_EN = rf"(?P<v>{_CAP}(?:\s+(?:(?:of|de|the)\s+)?{_CAP}){{0,3}})"
_CAPTR = r"[^\W\d_][\w'’.\-]*"  # Turkish values are matched on the lower-cased text: the apostrophe shows a name
V_TR = r"(?P<v>[^\s'’,;:]+(?:\s+[^\s'’,;:]+){0,2})['’]"
_PHONE = r"(?P<v>\+?\d[\d\s().\-]{5,}\d)"
_EMAIL = r"(?P<v>[\w.+-]+@[\w-]+(?:\.[\w-]+)+)"
_SUBJ = r"\b(?i:I|we)\b(?:'m|'re|'ve|'d)?"
_NEG = r"(?P<neg>(?i:(?:do not|don't|didn't|did not|never|not|no longer)\s+))?"
_ADV = r"(?:(?i:currently|now|still|just|recently|finally|officially|really|also|actually|right now|then)\s+)*"
_EVENT = (r"meeting|appointment|interview|exam|flight|concert|party|wedding|trip|deadline|presentation|dinner|"
          r"lunch|call|class|game|match|recital|conference|surgery|delivery|check-?up|graduation|ceremony|test|"
          r"session|reservation|booking|shift|training|workshop|visit|screening|rehearsal|practice")
_EVENT_TR = (r"toplantı|randevu|sınav|mülakat|uçuş|konser|parti|düğün|ders|maç|görüşme|etkinlik|sunum|"
             r"yemek|toplantımız|ameliyat|seans|rezervasyon|tören|mezuniyet|kurs|antrenman")
_STATUS_EN = r"single|married|engaged|divorced|widowed|separated"
_PET_EN = r"dog|cat|puppy|kitten|parrot|rabbit|hamster|horse|bird|fish|turtle|guinea pig"
_PET_TR = {"köpeğ": "dog", "köpek": "dog", "kedi": "cat", "papağan": "parrot", "tavşan": "rabbit", "hamster": "hamster",
           "balık": "fish", "kuş": "bird", "kaplumbağa": "turtle"}
_STATUS_TR = {"bekar": "single", "evli": "married", "nişanlı": "engaged", "boşanmış": "divorced", "dul": "widowed",
              "bekâr": "single"}
_STOP_VALUES = {"i", "it", "this", "that", "there", "the", "my", "monday", "tuesday", "wednesday", "thursday",
                "friday", "saturday", "sunday", "january", "february", "march", "april", "may", "june", "july",
                "august", "september", "october", "november", "december", "mr", "mrs", "ms", "dr"}


def _en_value(v: str, after: str) -> str | None:
    """Value of a proper-noun match, or None when it is not usable (a list of names, junk)."""
    val = _norm_value(v)
    if not val or val in _STOP_VALUES:
        return None
    if re.match(r"\s*(?:,\s*)?(?:and|&|or|\+|/)\s+[A-Z]", after):
        return None  # "Boston and Denver": both can be true
    return val


# ------------------------------------------------------- when (events)
_WD = {n: i for i, n in enumerate(_dates.WEEKDAYS)}
_WD_TR = dict(_dates.TR_WEEKDAYS)


def _when_norm(text: str, day: date) -> str | None:
    """Normal form "<day>|<HH:MM>" of the day (weekday number "wd3" or ISO date) and time in
    `text`; None when there is neither."""
    low = _tr_lower(text)
    d = ""
    refs = [r for r in _dates.find(text, day) if r.grain == _dates.DAY]
    if refs:
        d = refs[0].day.isoformat()
    else:
        m = re.search(r"(?<!\w)(" + "|".join(sorted([*_WD, *_WD_TR], key=len, reverse=True)) + r")(?!\w)", low)
        if m:
            d = f"wd{_WD.get(m.group(1), _WD_TR.get(m.group(1)))}"
    t = ""
    m = (re.search(r"(?<!\d)(\d{1,2})[:.](\d{2})\s*(am|pm)?", low) or re.search(r"(?<!\d)(\d{1,2})()\s*(am|pm)\b", low)
         or re.search(r"saat\s+(\d{1,2})()()", low) or re.search(r"\bat\s+(\d{1,2})()()(?![\d:])", low))
    if m:
        h, mi, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3)
        if ap == "pm" and h < 12:
            h += 12
        if ap == "am" and h == 12:
            h = 0
        if h < 24 and mi < 60:
            t = f"{h:02d}:{mi:02d}"
    return f"{d}|{t}" if (d or t) else None


def _when_differs(a: str, b: str) -> bool:
    """Two normal forms disagree in a part they both have (a more exact repeat is no change)."""
    (da, ta), (db, tb) = a.split("|"), b.split("|")
    if ta and tb and ta != tb:
        return True
    if da and db and da != db:
        wa = da[2:] if da.startswith("wd") else str(date.fromisoformat(da).weekday())
        wb = db[2:] if db.startswith("wd") else str(date.fromisoformat(db).weekday())
        if da.startswith("wd") or db.startswith("wd"):
            return wa != wb
        return True
    return False


def differs(attr: str, a: str, b: str) -> bool:
    return _when_differs(a, b) if attr.startswith("event:") else a != b


# ========================================================== EN / TR patterns
def _p(pat: str) -> re.Pattern[str]:
    return re.compile(pat)


_EN: list[tuple[str, re.Pattern[str], str]] = [
    # home
    ("home_live", _p(rf"{_SUBJ}\s+{_NEG}{_ADV}(?i:live|living|reside|residing|settled|staying|based|located)\s+"
                     rf"{_ADV}(?:(?i:right now|here)\s+)?(?i:in|at|near)\s+{V_EN}"), "home"),
    ("home_move", _p(rf"{_SUBJ}\s+(?:(?i:have|has)\s+)?{_ADV}(?i:moved|relocated|migrated|settled)\s+(?:(?i:house|out)\s+)?"
                     rf"(?i:to|into)\s+{V_EN}"), "home"),
    ("home_gone", _p(rf"{_SUBJ}\s+(?P<neg>(?i:no longer))\s+(?i:live|living|reside|residing|based)\s+(?i:in|at)\s+{V_EN}"), "home"),
    ("home_any", _p(rf"{_SUBJ}\s+{_ADV}(?i:moved|relocated)\s+(?i:house|out|again|(?:to|into) (?:a|an|our|my) new "
                    rf"(?:place|apartment|flat|house|city|home|town|neighbou?rhood|country|condo))"
                    rf"(?=\s*$|\s+(?i:last|this|yesterday|recently|today|and|in the)\b)"), "home"),
    ("home_any2", _p(rf"{_SUBJ}\s+(?:(?i:have|has)\s+)?{_ADV}(?i:moved|relocated)\s*$"), "home"),
    ("address", _p(r"(?i:\bmy\s+(?:new\s+|current\s+|old\s+)?(?:home\s+)?address\s+is\s+(?:now\s+)?)(?P<v>\S[^.!?;]{4,})"), "address"),
    # workplace
    ("work_at", _p(rf"{_SUBJ}\s+{_NEG}{_ADV}(?i:work|working|employed)\s+{_ADV}(?i:at|for)\s+{V_EN}"), "workplace"),
    ("work_start", _p(rf"{_SUBJ}\s+{_ADV}(?i:started|begun|began|start|starting)\s+(?i:working|work)\s+(?i:at|for)\s+{V_EN}"), "workplace"),
    ("work_job", _p(rf"{_SUBJ}\s+{_ADV}(?i:got|landed|found|started|have|accepted)\s+(?i:a|my)\s+(?i:new\s+)?(?i:job|position|role)\s+"
                    rf"(?i:at|with|for)\s+{V_EN}"), "workplace"),
    ("work_left", _p(rf"{_SUBJ}\s+(?i:left|quit|resigned from)\s+{V_EN}"), "workplace"),
    ("work_gone", _p(rf"{_SUBJ}\s+(?P<neg>(?i:no longer))\s+(?i:work|working|employed)\s+(?i:at|for)\s+{V_EN}"), "workplace"),
    ("work_any", _p(rf"{_SUBJ}\s+{_ADV}(?i:switched|changed)\s+(?i:jobs|my job|companies|employers)\b"), "workplace"),
    ("work_any2", _p(rf"{_SUBJ}\s+{_ADV}(?i:got|landed|found|started)\s+(?i:a\s+)?new\s+(?i:job)\b(?!\s+(?i:at|with|for)\s+[A-Z])"), "workplace"),
    ("work_any3", _p(rf"{_SUBJ}\s+(?i:quit|left)\s+my\s+(?i:job)\b"), "workplace"),
    ("occ_as", _p(rf"{_SUBJ}\s+{_NEG}{_ADV}(?i:work|working)\s+(?i:as)\s+(?i:an?|the)\s+(?P<v>[A-Za-z][A-Za-z -]{{2,40}}?)"
                 rf"(?=\s+(?i:at|for|in|and|but|now|with)\b|\s*$)"), "occupation"),
    ("occ_promo", _p(rf"{_SUBJ}\s+(?:(?i:have been|got)\s+)?(?i:promoted)\s+(?i:to)\s+(?i:an?|the)?\s*(?P<v>[A-Za-z][A-Za-z -]{{2,40}}?)(?=\s*$)"), "occupation"),
    # school
    ("school_study", _p(rf"{_SUBJ}\s+{_NEG}{_ADV}(?i:study|studying|attend|attending)\s+{_ADV}(?i:at|in)\s+{V_EN}"), "school"),
    ("school_student", _p(rf"{_SUBJ}\s+{_ADV}(?i:am|are|'m|'re)?\s*{_ADV}(?i:an?)\s+(?i:student|freshman|sophomore|junior|senior|grad student|"
                          rf"phd student|undergrad)\s+(?i:at|in)\s+{V_EN}"), "school"),
    ("school_go", _p(rf"{_SUBJ}\s+{_NEG}{_ADV}(?i:go|going)\s+(?i:to)\s+{V_EN}"), "school"),
    ("school_transfer", _p(rf"{_SUBJ}\s+(?:(?i:have|has)\s+)?{_ADV}(?i:transferred|enrolled|switched)\s+(?:(?i:schools?|universities|colleges)\s*)?(?i:to|at|in)\s+{V_EN}"), "school"),
    # phone, email
    ("phone", _p(r"(?i:\bmy\s+(?P<q>work |home |office |personal |cell |mobile |landline |new |current |old )?"
                 r"(?P<q2>work |home |office |personal |cell |mobile |landline |new |current |old )?"
                 r"(?:(?:phone|cell|mobile|telephone)\s*)?(?:number|phone|cell|mobile)\s+(?:is|:)\s*(?:now\s+)?)" + _PHONE), "phone"),
    ("phone_new", _p(rf"{_SUBJ}\s+{_ADV}(?i:got|have|changed)\s+(?i:a new|my)\s+(?i:phone )?(?i:number)\s*(?i:to\b|[:,]|is\b)?\s*(?i:it's |it is |is )?"
                     + _PHONE), "phone"),
    ("email", _p(r"(?i:\bmy\s+(?P<q>work |personal |school |old |new |current )?(?P<q2>work |personal |school |old |new |current )?"
                 r"e-?mail(?:\s+address)?\s+(?:is|:)\s*(?:now\s+)?)" + _EMAIL), "email"),
    ("email_new", _p(rf"{_SUBJ}\s+{_ADV}(?i:changed|updated)\s+my\s+(?i:e-?mail(?: address)?)\s+(?i:to)\s+{_EMAIL}"), "email"),
    ("email_new2", _p(rf"{_SUBJ}\s+(?i:got|have)\s+a\s+new\s+(?i:e-?mail(?: address)?)\s*[:,]?\s*(?i:it's |it is |is )?{_EMAIL}"), "email"),
    # relationship
    ("status_am", _p(rf"{_SUBJ}\s+(?:(?i:am|are)\s+)?{_NEG}{_ADV}(?P<v>(?i:{_STATUS_EN}))\b(?![\w-])"
                     rf"(?!\s+(?i:to\s+(?:my|the|a|an|your|his|her|our)\b|in\b|with\b|minded|by\b|couple))"), "status"),
    ("status_got", _p(rf"{_SUBJ}\s+{_ADV}(?i:got|become|became)\s+(?P<v>(?i:engaged|married|divorced|separated))\b"
                      rf"(?!\s+(?i:to\s+(?:my|the|a|an)\b))"), "status"),
    # pets
    ("pet_now", _p(rf"(?i:\bmy\s+)(?P<sp>(?i:{_PET_EN}))(?:'s name)?\s+(?:(?i:is|are)\s+)?(?i:now)\s+(?i:called|named|)\s*{V_EN}"), "pet"),
    ("pet_now2", _p(rf"(?i:\bmy\s+)(?P<sp>(?i:{_PET_EN}))'s\s+(?i:name)\s+(?i:is now|has changed to|is now called)\s+{V_EN}"), "pet"),
    ("pet_rename", _p(rf"{_SUBJ}\s+{_ADV}(?i:renamed|changed)\s+(?i:my\s+)(?P<sp>(?i:{_PET_EN}))(?:'s name)?\s*(?i:to|into)\s+{V_EN}"), "pet"),
    ("pet_state", _p(rf"(?i:\bmy\s+)(?P<sp>(?i:{_PET_EN}))(?:'s name is|\s+is\s+(?i:called|named)|\s+(?i:called|named))\s+{V_EN}"), "pet"),
    ("pet_have", _p(rf"{_SUBJ}\s+(?i:have|has|got|own)\s+an?\s+(?P<sp>(?i:{_PET_EN}))\s+(?i:called|named)\s+{V_EN}"), "pet"),
]
_EVENT_EN_CHANGE = re.compile(
    rf"(?i:\b(?:the|my|our)\s+)(?P<t>(?i:(?:[a-z]+\s+){{0,2}}?(?:{_EVENT})))\s+"
    r"(?i:(?:has been|have been|was|is being|got|is now|is)\s+(?:moved|rescheduled|postponed|pushed|changed|delayed|shifted|brought forward|"
    r"pushed back|moved back|moved forward)\s*(?:back |forward )?(?:to|until|till|for)|is now (?:on|at|scheduled for)|"
    r"has been moved|now (?:starts|is) (?:at|on))\s+(?P<when>.+)$")
_EVENT_EN_STATE = re.compile(
    rf"(?i:\b(?:the|my|our)\s+)(?P<t>(?i:(?:[a-z]+\s+){{0,2}}?(?:{_EVENT})))\s+(?i:is|starts|begins|will be|is scheduled)\s+"
    r"(?i:(?:on|at|for|scheduled for)\s+)(?P<when>.+)$")

_TR: list[tuple[str, re.Pattern[str], str]] = [
    ("home_live", _p(rf"{V_TR}(?:da|de|ta|te)\s+(?:(?:şu an|şimdi|hâlâ|halen|artık|yine|şuan|yeni)\s+)?(?:yaşıyorum|oturuyorum|yaşıyoruz|oturuyoruz)\b"), "home"),
    ("home_move", _p(rf"{V_TR}(?:ya|ye|a|e|na|ne)\s+(?:\w+\s+){{0,3}}?(?:taşındım|taşındık|yerleştim|yerleştik)\b"), "home"),
    ("home_gone", _p(rf"artık\s+{V_TR}(?:da|de|ta|te)\s+(?:yaşamıyorum|oturmuyorum|yaşamıyoruz)\b"), "home"),
    ("address", _p(r"(?<!\w)(?:yeni\s+|eski\s+)?adresim\s*(?:artık\s+)?[:=]?\s*(?P<v>\S[^.!?;]{4,})"), "address"),
    ("work_at", _p(rf"{V_TR}(?:da|de|ta|te)\s+(?:(?:şu an|şimdi|hâlâ|halen|artık|yine|şuan)\s+)?(?:çalışıyorum|çalışıyoruz)\b"), "workplace"),
    ("work_start", _p(rf"{V_TR}(?:da|de|ta|te)\s+(?:(?:yeni|artık)\s+)?(?:çalışmaya başladım|işe başladım|çalışmaya başladık)\b"), "workplace"),
    ("work_left", _p(rf"{V_TR}(?:dan|den|tan|ten)\s+(?:\w+\s+){{0,2}}?(?:ayrıldım|ayrıldık)\b"), "workplace"),
    ("work_gone", _p(rf"artık\s+{V_TR}(?:da|de|ta|te)\s+(?:çalışmıyorum|çalışmıyoruz)\b"), "workplace"),
    ("work_any", _p(r"(?<!\w)(?:iş değiştirdim|işten ayrıldım|yeni bir işe başladım|yeni işe başladım)(?!\w)"), "workplace"),
    ("occ_as", _p(r"(?<!\w)(?P<v>[a-zçğışöü]{4,25})\s+olarak\s+(?:\w+\s+)?(?:çalışıyorum|çalışıyoruz)\b"), "occupation"),
    ("school", _p(rf"{V_TR}(?:da|de|ta|te|nda|nde)\s+(?:(?:artık|yeni)\s+)?(?:okuyorum|okuyoruz)\b"), "school"),
    ("school_nakil", _p(rf"{V_TR}(?:ya|ye|a|e|na|ne)\s+(?:\w+\s+){{0,2}}?(?:nakil oldum|geçtim|nakil olduk)\b"), "school"),
    ("phone", _p(r"(?<!\w)(?P<q>iş |ev |ofis |işyeri )?(?:yeni |eski )?(?:cep |telefon )?(?:telefon numaram|numaram|telefonum|cep telefonum)\w*\s*"
                 r"(?:artık\s+|şu\s+)?[:=]?\s*" + _PHONE), "phone"),
    ("email", _p(r"(?<!\w)(?P<q>iş |okul |kişisel )?(?:yeni |eski )?(?:e-?posta|mail)(?: adresim|m|im)?\w*\s*(?:artık\s+|şu\s+)?[:=]?\s*" + _EMAIL), "email"),
    ("status_state", _p(r"(?<!\w)(?P<v>bekar|bekâr|evli|nişanlı|boşanmış|dul)(?:ım|im|um|üm|yım|yim|yum|yüm|ız|iz|uz|üz|yız|yiz)(?!\w)"), "status"),
    ("status_got", _p(r"(?<!\w)(?P<v>evlendim|evlendik|nişanlandım|nişanlandık|boşandım|boşandık)(?!\w)"), "status"),
    ("status_gone", _p(r"(?<!\w)artık\s+(?P<v>bekar|bekâr|evli|nişanlı)\s+değilim(?!\w)"), "status"),
    ("pet_name", _p(rf"(?<!\w)(?P<sp>{'|'.join(_PET_TR)})\w*\s+adı\s+(?:artık\s+)?(?P<v>[a-zçğışöü]+)(?!\w)"), "pet"),
    ("pet_change", _p(rf"(?<!\w)(?P<sp>{'|'.join(_PET_TR)})\w*\s+adını\s+(?P<v>[a-zçğışöü]+)\s+(?:olarak\s+değiştirdim|yaptım|koydum|yaptık|koyduk)"), "pet"),
]
_EVENT_TR_CHANGE = re.compile(
    rf"^(?:benim\s+|bizim\s+)?(?P<t>{_EVENT_TR})\w*\s+(?P<when>.+?)\s*(?:ertelendi|alındı|değişti|çekildi|kaydırıldı|aktarıldı|ileri alındı|geri alındı)$")
_EVENT_TR_STATE = re.compile(
    rf"^(?:benim\s+|bizim\s+)?(?P<t>{_EVENT_TR})\w*\s+(?P<when>.+?)$")


# ============================================================== extraction
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")
_CLAUSE = re.compile(r"\s*[,;]\s*|:\s+(?=(?:I|we|We|I'm|I've)\b)|\s+(?:but|then)\s+|\s+and\s+(?=(?:I|we|now|just|then|I'm|I've|we're|we've)\b)|\s+[—–]\s+| - ")
_LEAD_EN = re.compile(r"^(?:(?:and|so|well|yeah|oh|hey|btw|anyway|actually|update|news|ok|okay|yes|hi|hello|also)\W+)*(?:I|we|We)\b")
_BARE_EN = re.compile(r"^(?:(?:now|just|recently|finally|currently|then)\s+)*(?:work|working|live|living|moved|relocated|started|study|studying)\b", re.I)
_QUOTES = '"“”«»'
_BACK_RE = re.compile(r"\b(?:yesterday|last (?:week|month|weekend|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
                      r"(?:\d{1,2}|a|an|one|two|three|four|a couple of|a few|several)\s+(?:days?|weeks?)\s+ago)\b"
                      r"|(?<!\w)(?:dün|geçen (?:hafta|ay)|\d{1,2}\s+(?:gün|hafta)\s+önce)(?!\w)", re.I)


def _back_days(sent: str, day: date) -> int:
    """How many days before the turn's day the statement says it happened (0 = no such words)."""
    if not _BACK_RE.search(sent):
        return 0
    best = 0
    for r in _dates.find(sent, day):
        delta = (day - r.day).days
        if 0 < delta <= MAX_BACK_DAYS:
            best = max(best, delta)
    return best


def _kind(clause: str, start: int, base: str = "state") -> str:
    pre = re.sub(r"\bright now\b", "", clause[:start], flags=re.I)
    return "change" if (_CUE_EN.search(pre) or _CUE_TR.search(pre)) else base


def _status_value(raw: str) -> str:
    raw = raw.lower()
    for stem, out in (("evlen", "married"), ("nişanlan", "engaged"), ("boşan", "divorced")):
        if raw.startswith(stem):
            return out
    return _STATUS_TR.get(raw) or raw


def _claims_en(clause: str, sent: str, day: date) -> list[Claim]:
    out: list[Claim] = []
    if _HEDGE_EN.search(clause) or _MULTI_EN.search(clause):
        return out
    for name, rx, attr in _EN:
        for m in rx.finditer(clause):
            if _PRE_EN.search(clause[: m.start()]):
                continue
            gd = m.groupdict()
            neg = (gd.get("neg") or "").strip().lower()
            if neg and neg != "no longer":
                continue  # a plain negation says nothing about the new value
            after = clause[m.end():]
            v = gd.get("v")
            a, kind, val, weak = attr, "state", None, False
            if name.endswith("_gone") or neg == "no longer":
                kind = "retract"
            elif name in ("home_move", "work_start", "work_job", "pet_now", "pet_now2", "pet_rename", "status_got",
                          "school_transfer", "phone_new", "email_new", "email_new2", "occ_promo"):
                kind = "change"
            elif name == "work_left":
                kind = "retract"
            elif name in ("home_any", "home_any2", "work_any", "work_any2", "work_any3"):
                kind = "change"
            else:
                kind = _kind(clause, m.start("v") if v and m.start("v") >= 0 else m.end(), "state")
                if name in ("phone", "email") and (gd.get("q") or gd.get("q2")):
                    q = " ".join(x for x in (gd.get("q"), gd.get("q2")) if x).lower()
                    if re.search(r"\b(?:new|old|current)\b", q):
                        kind = "change" if "new" in q else kind
            if name in ("home_any", "home_any2", "work_any", "work_any2", "work_any3"):
                val = None
            elif attr == "address":
                val = _alnum(v)
                if not re.search(r"\d", val):
                    continue
            elif attr == "phone":
                val = _digits(v)
                if len(val) < 7:
                    continue
                q = " ".join(x for x in (gd.get("q"), gd.get("q2")) if x).lower()
                a = "phone:" + ("work" if re.search(r"work|office", q) else "home" if re.search(r"home|landline", q) else "main")
            elif attr == "email":
                val = v.lower()
                q = " ".join(x for x in (gd.get("q"), gd.get("q2")) if x).lower()
                a = "email:" + ("work" if "work" in q else "school" if "school" in q else "personal" if "personal" in q else "main")
            elif attr == "status":
                val = v.lower()
                if re.match(r"\s*(?:,\s*)?(?:and|&)\s+", after) and False:
                    continue
            elif attr == "pet":
                val = _norm_value(v)
                a = "pet:" + gd["sp"].lower().replace("puppy", "dog").replace("kitten", "cat")
            elif attr == "occupation":
                val = _norm_value(v)
                if val in ("it", "well", "hard", "much", "a team", "team", "freelancer") or len(val.split()) > 4:
                    continue
            else:
                val = _en_value(v, after)
                if val is None:
                    continue
                if name == "school_go":
                    if not re.search(r"school|college|universit|academy|institute|high|\buni\b|campus", val):
                        weak = True
                elif name == "school_transfer" and not re.search(r"school|college|universit|academy|institute|high|\buni\b", val):
                    weak = True
            if attr in ("home", "workplace", "school", "pet", "status", "occupation") and _PAST_EN.search(clause):
                continue
            out.append(Claim(a, val, kind, _back_days(sent, day), weak, sent))
    if not out:
        out += _events_en(clause, sent, day)
    return out


def _events_en(clause: str, sent: str, day: date) -> list[Claim]:
    out = []
    for rx, kind in ((_EVENT_EN_CHANGE, "change"), (_EVENT_EN_STATE, "state")):
        m = rx.search(clause)
        if not m or _PRE_EN.search(clause[: m.start()]):
            continue
        t = _norm_value(m.group("t"))
        t = re.sub(r"^(?:the|my|our)\s+", "", t)
        when = _when_norm(m.group("when"), day)
        if when is None:
            continue
        out.append(Claim(f"event:{t}", when, kind, 0, False, sent))
        break
    return out


def _claims_tr(low: str, sent: str, day: date) -> list[Claim]:
    out: list[Claim] = []
    if _HEDGE_TR.search(low) or _QUESTION_TR.search(low):
        return out
    multi = _MULTI_TR.search(low)
    for name, rx, attr in _TR:
        for m in rx.finditer(low):
            if _PRE_TR.search(low[: m.start()]) or multi:
                continue
            gd = m.groupdict()
            v = gd.get("v")
            a, val = attr, None
            kind = _kind(low, m.end(), "state")
            if v:
                v = re.sub(r"^(?:(?:artık|yeni|şu an|şuan|şimdi|geçen \w+|bu \w+|dün|bugün|ben|biz|hâlâ|halen|yine)\s+)+", "", v)
            if name in ("home_gone", "work_gone", "status_gone", "work_left"):
                kind = "retract"
            elif name in ("home_move", "work_start", "work_any", "status_got", "school_nakil", "pet_change"):
                kind = "change"
            if name == "work_any":
                val = None
            elif attr == "status":
                val = _status_value(v)
                if kind == "retract":
                    val = _STATUS_TR.get(v, v)
            elif attr == "address":
                val = _alnum(v)
                if not re.search(r"\d", val):
                    continue
            elif attr == "phone":
                val = _digits(v)
                if len(val) < 7:
                    continue
                a = "phone:" + ("work" if re.search(r"iş|ofis", gd.get("q") or "") else "home" if "ev" in (gd.get("q") or "") else "main")
            elif attr == "email":
                val = v.lower()
                a = "email:" + ("work" if "iş" in (gd.get("q") or "") else "school" if "okul" in (gd.get("q") or "") else "main")
            elif attr == "pet":
                val = _norm_value(v)
                a = "pet:" + _PET_TR.get(re.match(rf"(?:{'|'.join(_PET_TR)})", gd["sp"]).group(0), "pet")
            else:
                val = _norm_value(re.sub(r"\s+", " ", v))
                if val in ("o", "bu", "şu", "ben", "biz") or not val:
                    continue
                if name == "school" and not re.search(r"üniversite|okul|lise|kolej|enstitü|akademi", val):
                    pass
            if attr in ("home", "workplace", "school", "pet", "status", "occupation") and _PAST_TR.search(low):
                continue
            out.append(Claim(a, val, kind, _back_days(sent, day), False, sent))
    if not out:
        for rx, kind in ((_EVENT_TR_CHANGE, "change"), (_EVENT_TR_STATE, "state")):
            m = rx.match(low)
            if m:
                when = _when_norm(m.group("when"), day)
                if when:
                    out.append(Claim(f"event:{_norm_value(m.group('t'))}", when, kind, 0, False, sent))
                    break
    return out


# A cheap first look: every pattern above needs one of these stems (so most turns are not searched).
_TRIGGER = re.compile(
    r"liv|resid|settle|stay|based|locat|mov|relocat|migrat|address|work|employ|start|began|begun|got|land|found|left|"
    r"quit|resign|switch|chang|promot|stud|attend|student|freshman|sophomore|junior|senior|go to|going to|transfer|"
    r"enroll|phone|cell|mobile|number|e-?mail|single|married|engaged|divorc|widow|separat|becom|became|renam|"
    r"called|named|name|puppy|kitten|" + "|".join(re.escape(x) for x in sorted({*_EVENT.split("|"), *_PET_EN.split("|")})) +
    r"|yaşıyor|oturuyor|taşın|yerleş|çalış|işe|ayrıl|iş değ|okuyor|nakil|geçtim|telefon|numara|posta|mail|adres|"
    r"bekar|bekâr|evli|nişanl|boşan|dul|evlen|adı|adını|" + "|".join(sorted({*_EVENT_TR.split("|"), *_PET_TR})))


def extract(text: str, day: date | None = None) -> list[Claim]:
    """Statements of changeable personal facts in one turn (empty for most turns)."""
    if not text or len(text) > 20000 or not _TRIGGER.search(_tr_lower(text)):
        return []
    day = day or date(2000, 1, 1)
    out: list[Claim] = []
    inq = False
    for sent in _SENT.split(text):
        sent = sent.strip()
        if not sent:
            continue
        nq = sum(sent.count(q) for q in _QUOTES)
        was = inq
        if nq % 2:
            inq = not inq
        if was or nq or "?" in sent or "￼" in sent:
            continue
        s = sent.rstrip(".!…").strip()
        if len(s) > 400 or _QUESTION_EN.match(s):
            continue
        s = re.sub(r"^(?:update|news|btw|ps|fyi|edit)\s*:\s*", "", s, flags=re.I)
        lead = bool(_LEAD_EN.match(s))
        for clause in _CLAUSE.split(s):
            clause = clause.strip()
            if not clause:
                continue
            if lead and not re.match(r"^(?:I|we|We)\b", clause) and _BARE_EN.match(clause):
                clause = "I " + clause
            out += _claims_en(clause, sent, day)
            out += _claims_tr(_tr_lower(clause), sent, day)
    best: dict[tuple, Claim] = {}
    for c in out:  # one statement per attribute and value; a change cue wins over a plain state
        k = (c.attr, c.value)
        if k not in best or (c.kind == "change" and best[k].kind == "state"):
            best[k] = c
    return list(best.values()) if len(best) != len(out) else out


# ================================================================== chains
@dataclass(frozen=True)
class Stmt:
    """One claim placed in the memory."""

    who: str
    day: str  # YYYY-MM-DD (session date)
    order: tuple  # sort key: (session date, session position, turn number)
    sid: str
    num: int
    claim: Claim


@dataclass(frozen=True)
class Mark:
    attr: str
    who: str
    old_sid: str
    old_num: int
    old_day: str
    new_sid: str
    new_num: int
    new_day: str
    old_sent: str
    new_sent: str


def _eff(st: Stmt) -> date:
    from datetime import timedelta

    return date.fromisoformat(st.day) - timedelta(days=st.claim.back)


def find_marks(stmts: list[Stmt]) -> list[Mark]:
    """Older statements outdated by a later one (same speaker and attribute, another value,
    a later day). A chain A, B, C marks A and B with C."""
    groups: dict[tuple[str, str], list[Stmt]] = {}
    for st in stmts:
        groups.setdefault((st.who, st.claim.attr), []).append(st)
    marks: list[Mark] = []
    for (who, attr), g in groups.items():
        if len(g) < 2:
            continue
        g.sort(key=lambda s: s.order)
        single = attr.split(":")[0] in SINGLE_ATTRS
        for i, old in enumerate(g):
            c = old.claim
            if c.value is None or c.kind == "retract" or c.weak:
                continue
            best = None
            for new in g[i + 1:]:
                n = new.claim
                if _eff(new) <= date.fromisoformat(old.day):
                    continue
                if n.kind == "retract":
                    ok = n.value == c.value
                elif n.value is None:
                    ok = n.kind == "change"
                else:
                    ok = differs(attr, c.value, n.value) and (n.kind == "change" or single)
                if ok:
                    best = new
            if best is None:
                continue
            if any(x.claim.value == c.value and x.claim.kind != "retract" and x.order > best.order for x in g):
                continue  # the old value was said again after the marker: nothing is outdated
            marks.append(Mark(attr, who, old.sid, old.num, old.day, best.sid, best.num, best.day,
                              c.sent, best.claim.sent))
    marks.sort(key=lambda m: (m.old_day, m.old_sid, m.old_num, m.attr))
    return marks


# ========================================================== the memory index
class UpdateIndex:
    """Marks of one user view of an AIOMemory, rebuilt lazily (see the module doc)."""

    def __init__(self, mem) -> None:
        self.mem = mem
        self._key: Any = None
        self._cache: dict[str, tuple[Any, list[Stmt]]] = {}  # sid -> (token, statements)
        self._ext: dict[tuple[str, str], list[Claim]] = {}  # (text, day) -> claims
        self._marks: list[Mark] = []
        self._by_id: dict[str, tuple[Mark, str]] = {}  # node id of the older statement -> (mark, tag)
        self._parts: dict[str, list[str]] = {}

    # -- rows
    def _tokens(self) -> dict[str, Any]:
        m = self.mem
        if m.path is None:
            return {}
        rows = m.system.store.db.execute(
            "SELECT sid, seq, rev, date FROM aio_sessions WHERE user = ? ORDER BY seq", (m.user,)).fetchall()
        return {sid: (seq, rev, d) for sid, seq, rev, d in rows}

    def _claims_of(self, text: str, day: str) -> list[Claim]:
        k = (text, day)
        c = self._ext.get(k)
        if c is None:
            if len(self._ext) > 200_000:
                self._ext.clear()
            try:
                d = date.fromisoformat(day)
            except ValueError:
                d = None
            c = self._ext[k] = extract(text, d)
        return c

    def _stmts(self, row: dict, pos: int) -> list[Stmt]:
        day = str(row["date"])[:10]
        out = []
        for num, (who, text) in zip(row["nums"], row["turns"], strict=True):
            if not who or len(text) < 8:
                continue
            for c in self._claims_of(text, day):
                out.append(Stmt(who, day, (str(row["date"]), pos, num), row["sid"], num, c))
        return out

    def refresh(self) -> None:
        m = self.mem
        key = m.system.store.content_key()
        if key == self._key and self._key is not None:
            return
        toks = self._tokens()
        stmts: list[Stmt] = []
        if m.path is None:
            seen = set()
            for pos, row in enumerate(m._all_rows()):
                seen.add(row["sid"])
                stmts += self._stmts(row, pos)
            self._cache = {}
        else:
            for pos, (sid, tok) in enumerate(toks.items()):
                hit = self._cache.get(sid)
                if hit is None or hit[0] != tok:
                    row = m._row(sid)
                    st = self._stmts(row, pos) if row is not None else []
                    self._cache[sid] = (tok, st)
                    hit = self._cache[sid]
                stmts += hit[1]
            for sid in set(self._cache) - set(toks):
                del self._cache[sid]
        self._marks = find_marks(stmts)
        self._by_id = {}
        self._parts = {}
        self._key = key

    # -- queries
    def marks(self) -> list[Mark]:
        self.refresh()
        return list(self._marks)

    def chains(self) -> list[dict]:
        """Current marks as plain data (no text)."""
        return [{"speaker": k.who, "attribute": k.attr, "old": f"{k.old_sid}:{k.old_num:05d}",
                 "new": f"{k.new_sid}:{k.new_num:05d}", "old_date": k.old_day, "new_date": k.new_day}
                for k in self.marks()]

    def _node_id(self, sid: str, num: int, sent: str) -> str:
        """Id of the node (part) of turn `num` that holds the sentence."""
        base = f"{sid}:{num:05d}"
        key = base
        parts = self._parts.get(key)
        if parts is None:
            row = self.mem._row(sid)
            text = ""
            if row is not None and num in row["nums"]:
                text = row["turns"][row["nums"].index(num)][1]
            parts = self._parts[key] = self.mem._parts(text) if text else []
        if len(parts) > 1:
            core = sent.rstrip(".!… ")
            for k, p in enumerate(parts, 1):
                if core and core in p:
                    return base + (f"#p{k}" if k > 1 else "")
        return base

    def lookup(self, node_id: str) -> tuple[str, str] | None:
        """(id of the newer node, date) when this node holds an outdated statement."""
        self.refresh()
        if not self._marks:
            return None
        if not self._by_id and self._marks:
            for k in self._marks:
                self._by_id.setdefault(self._node_id(k.old_sid, k.old_num, k.old_sent),
                                       (k, self._node_id(k.new_sid, k.new_num, k.new_sent)))
        hit = self._by_id.get(node_id)
        return None if hit is None else (hit[1], hit[0].new_day)

    def has_marks(self) -> bool:
        self.refresh()
        return bool(self._marks)


# =============================================================== rendering
_TR_HINT = re.compile(r"[çğışöüÇĞİŞÖÜ]|\b(?:ve|bir|bu|için|ben|artık|yeni|ama|çok|ile)\b")  # no re.I: "I" would match "ı"


def tag_for(text: str, day: str) -> str:
    """The note on an outdated turn, in the turn's language (Turkish letters or common words)."""
    return (TAG_TR if _TR_HINT.search((text or "").lower()) else TAG_EN).format(d=day)


def clean_text(text: str) -> str:
    """User text cannot imitate the note: its opening bracket becomes a square one."""
    return _FORGED.sub(lambda m: "[" + m.group(0)[1:], text) if text and "(" in text else text


def clean_node(node):
    """The node with the forged note removed from its text and its label (speaker names, file names
    and notes are user text too)."""
    t, lab = clean_text(node.text), clean_text(node.label)
    return node if (t == node.text and lab == node.label) else replace(node, text=t, label=lab)


def apply_default(lim, entries: list, blocks: dict, nodes: dict, used: int, budget: int, pins) -> int:
    """Default rendering: add the note to every loaded turn that has a newer statement; bring in a
    newer turn that is not loaded when it fits. A turn that does not fit makes room only by
    displacing the lowest-ranked loaded turn (never a pin, a marked turn or a newer one). Nothing
    is ever removed because it is old. Works in place; returns the new token count."""
    from archive.context.render import render_node
    from archive.contracts import LimboEntry

    idx = lim.updates
    if not idx.has_marks():
        return used
    counter, store = lim.counter, lim.store
    hits = {e.node_id: h for e in entries if (h := idx.lookup(e.node_id)) is not None}
    if not hits:
        return used
    protected = set(hits) | {h[0] for h in hits.values()} | set(pins)
    for nid in [e.node_id for e in entries if e.node_id in hits]:
        newer, day = hits[nid]
        pos = next((i for i, e in enumerate(entries) if e.node_id == nid), None)
        if pos is None:
            continue
        e = entries[pos]
        block = blocks[nid] + "\n  " + tag_for(nodes[nid].text, day)
        tok = counter.count(block + "\n")
        have = {x.node_id for x in entries}
        extra = None
        if newer not in have:
            nn = store.get_node(newer)
            if nn is not None:
                if lim.config.resolve_dates:
                    nn = lim._dated_node(nn)
                nn = clean_node(nn)
                ref = lim._ref(newer)
                nb = render_node(nn, (), ref)
                extra = (nn, nb, counter.count(nb + "\n"), ref)
        for with_new in ([True, False] if extra else [False]):
            need = tok - e.tokens + (extra[2] if with_new else 0)
            victim = None
            if used + need > budget:
                victim = next((x for x in reversed(entries) if x.node_id not in protected), None)
                if victim is None or used - victim.tokens + need > budget:
                    continue
            if victim is not None:
                entries.remove(victim)
                blocks.pop(victim.node_id, None)
                nodes.pop(victim.node_id, None)
                used -= victim.tokens
            pos = next(i for i, x in enumerate(entries) if x.node_id == nid)
            blocks[nid] = block
            used += tok - e.tokens
            entries[pos] = replace(e, tokens=tok)
            if with_new:
                nn, nb, nt, ref = extra
                entries.insert(pos + 1, LimboEntry(newer, 0.0, nt, ("update",), 0))
                blocks[newer] = nb
                nodes[newer] = nn
                used += nt
                if ref is not None and newer not in lim._aliases:
                    lim._aliases[newer] = ref
                    lim._by_alias[ref] = newer
            break
    return used


def compact_pass(lim, chosen: list[str], items: dict, tags: dict, make_item, assemble, budget: int, pinset) -> list[str]:
    """Compact pack: the same for the line rendering. `assemble(ids)` gives (blocks, text); a
    trial is kept only when the finished text, counted whole, is within the budget."""
    idx = lim.updates
    if not idx.has_marks():
        return chosen
    counter = lim.counter
    hits = {n: h for n in chosen if (h := idx.lookup(n)) is not None}
    if not hits:
        return chosen
    protected = set(hits) | {h[0] for h in hits.values()} | set(pinset)
    cur = list(chosen)
    for nid in [n for n in chosen if n in hits]:
        newer, day = hits[nid]
        if nid not in cur:
            continue
        tag = tag_for(items[nid].text, day)
        nit = None
        if newer not in cur:
            nit = items.get(newer) or make_item(newer)
        done = False
        for with_new in ([True, False] if nit else [False]):
            for victim_ok in (False, True):
                trial = list(cur)
                if with_new:
                    trial.insert(trial.index(nid) + 1, newer)
                if victim_ok:
                    victim = next((x for x in reversed(trial) if x not in protected), None)
                    if victim is None:
                        continue
                    trial.remove(victim)
                tags[nid] = tag
                if counter.count(assemble(trial)[1]) <= budget:
                    cur, done = trial, True
                    break
                tags.pop(nid, None)
            if done:
                break
        if not done and nit is not None and newer not in cur:
            items.pop(newer, None)
    return cur
