"""Every script: the default token estimate, keyword search and the upgrade of older files. The
keyword tests ask the store's word search alone; packs are measured with the Gemma tokenizer
where the model is there."""

import math
import random
import sqlite3

import pytest

from archive import modelhome
from archive.casefold import fold, index_text, tokens
from archive.contracts import NodeKind
from archive.ctxindex import PREV_SPACELESS, _head
from archive.ltm.sqlite_store import SQLiteLTM
from archive.tokens import DEFAULT_COUNTER
from archive.vb7 import Archive

COUNT = DEFAULT_COUNTER.count
DATE = "2023-05-01"

# language -> ([stored messages], [(question, index of the message that answers it)])
LANGUAGES = {
    "en": (["My cat is called Miso and she is five years old.", "We are moving to Leeds next month.",
            "The doctor told me to drink less coffee."],
           [("What is the name of my cat?", 0), ("Where are we moving?", 1), ("What did the doctor say about coffee?", 2)]),
    "zh": (["我的猫叫米米，今年五岁了。", "下个月我们打算搬到成都。", "医生说我应该少喝咖啡。"],
           [("我的猫叫什么名字？", 0), ("我们要搬到哪里？", 1), ("医生对咖啡是怎么说的？", 2)]),
    "ja": (["うちの猫の名前はミミで、今年五歳です。", "来月、京都に引っ越すつもりです。", "お医者さんにコーヒーを減らすように言われました。"],
           [("猫の名前は何ですか？", 0), ("どこに引っ越しますか？", 1), ("コーヒーについて何と言われた？", 2)]),
    "ko": (["우리 고양이는 올해 다섯 살이 됐어.", "다음 달에 부산으로 이사해.", "의사가 커피를 줄이라고 했어."],
           [("고양이가 몇 살이야?", 0), ("이사는 어디로 가?", 1), ("커피에 대해 의사는 뭐래?", 2)]),
    "th": (["แมวของฉันชื่อมีมี่ อายุห้าขวบแล้ว", "เดือนหน้าเราจะย้ายไปเชียงใหม่", "หมอบอกว่าฉันควรดื่มกาแฟให้น้อยลง"],
           [("แมวของฉันชื่ออะไร", 0), ("เราจะย้ายไปที่ไหน", 1), ("หมอพูดเรื่องกาแฟว่าอย่างไร", 2)]),
    "ar": (["قِطَّتِي اسْمُهَا مِيمِي وَعُمْرُهَا خَمْسُ سَنَوَاتٍ.", "سننتقل إلى الإسكندرية الشهر القادم.", "قال الطبيب أن أقلل من القهوة."],
           [("ما اسمها قطتي؟", 0), ("متى سننتقل؟", 1), ("ماذا قال الطبيب عن القهوة؟", 2)]),
    "he": (["לחתולה שלי קוראים מימי והיא בת חמש.", "בחודש הבא אנחנו עוברים לחיפה.", "הרופא אמר לי לשתות פחות קפה."],
           [("איך קוראים לחתולה שלי?", 0), ("לאן אנחנו עוברים?", 1), ("מה הרופא אמר על קפה?", 2)]),
    "hi": (["मेरी बिल्ली का नाम मिमी है और वह पाँच साल की है।", "अगले महीने हम पुणे जा रहे हैं।", "डॉक्टर ने कहा कि मुझे कॉफ़ी कम पीनी चाहिए।"],
           [("मेरी बिल्ली का नाम क्या है?", 0), ("हम पुणे कब जा रहे हैं?", 1), ("डॉक्टर ने कॉफ़ी के बारे में क्या कहा?", 2)]),
    "ru": (["Мою кошку зовут Мими, ей пять лет.", "В следующем месяце мы переезжаем в Казань.", "Врач сказал мне пить меньше кофе."],
           [("Как зовут мою кошку?", 0), ("Куда мы переезжаем?", 1), ("Что сказал врач про кофе?", 2)]),
    "el": (["Η γάτα μου λέγεται Μίμη και είναι πέντε χρονών.", "Τον άλλο μήνα μετακομίζουμε στη Θεσσαλονίκη.", "Ο γιατρός είπε να πίνω λιγότερο καφέ."],
           [("Πώς λέγεται η γάτα μου;", 0), ("Πού μετακομίζουμε;", 1), ("Τι είπε ο γιατρός για τον καφέ;", 2)]),
    "de": (["Meine Katze heißt Mimi und ist fünf Jahre alt.", "Nächsten Monat ziehen wir nach Köln.", "Der Arzt sagt, ich soll weniger Kaffee trinken."],
           [("Wie heißt meine Katze?", 0), ("Wohin ziehen wir?", 1), ("Was sagt der Arzt über Kaffee?", 2)]),
    "fr": (["Ma chatte s'appelle Mimi et elle a cinq ans.", "Le mois prochain, nous déménageons à Besançon.", "Le médecin m'a dit de boire moins de café."],
           [("Comment s'appelle ma chatte ?", 0), ("Où déménageons-nous ?", 1), ("Qu'a dit le médecin sur le café ?", 2)]),
    "tr": (["Kedimin adı Mimi, bu yıl beş yaşında.", "Gelecek ay İzmir'e taşınıyoruz.", "Doktor kahveyi azaltmamı söyledi."],
           [("Kedimin adı ne?", 0), ("Ne zaman İzmir'e taşınıyoruz?", 1), ("Doktor kahve için ne söyledi?", 2)]),
    "vi": (["Con mèo của tôi tên là Mimi, năm nay năm tuổi.", "Tháng sau chúng tôi chuyển đến Đà Nẵng.", "Bác sĩ bảo tôi uống ít cà phê hơn."],
           [("Con mèo tên là gì?", 0), ("Chúng tôi chuyển đến đâu?", 1), ("Bác sĩ nói gì về cà phê?", 2)]),
}


def _open(path=None, window=8192, **config):
    return Archive.open(path, config={"embedder": "hashing", "context_index": "off", "reranker": "off",
                                      "warm_start": "off", **config}, window=window)


def _first(mem, question):
    store = mem.system.store
    hits = store.text_search(question, 1, kinds=[NodeKind.MEMORY])
    return None if not hits else store.get_node(hits[0].id).text


# ------------------------------------------------------------- keyword search
@pytest.mark.parametrize("lang", list(LANGUAGES))
def test_keyword_search_finds_the_message_in_its_language(lang, tmp_path):
    messages, asked = LANGUAGES[lang]
    for path, ram in ((None, True), (tmp_path / "a.db", True), (tmp_path / "b.db", False)):
        mem = _open(path, ram_index=ram)
        mem.add_session(DATE, [("me", m) for m in messages], sid="s")
        for question, want in asked:
            assert _first(mem, question) == messages[want], (lang, question, path, ram)
        mem.close()


ALPHABET = ("abcİI é_1.,! 中文猫。かな 고양이 ไม้ก่ำ किताब ि مَرَ שָׁ ｱﾞＡ１１ ǅẞﬁ½・々"
            "\u0307\u200d\ufe0f\u3000\U00020000")


def test_index_text_and_tokens_agree():
    rnd = random.Random(1)
    for _ in range(20_000):
        s = "".join(rnd.choice(ALPHABET) for _ in range(rnd.randint(0, 14)))
        body = index_text(s)
        assert tokens(body) == tokens(s) and index_text(body) == body, ascii(s)
        assert tokens(index_text(fold(s))) == tokens(s), ascii(s)  # an older index holds fold(s)


def test_words_by_script():
    assert tokens("iPhone很好。猫") == ["iphone", "很好", "猫"]
    assert tokens("我的猫叫") == ["我的", "的猫", "猫叫"]
    assert tokens("किताबें पढ़ना") == ["किताबें", "पढ़ना"]  # vowel signs stay in the word
    assert tokens("مَرْحَبًا ١٢") == ["مرحبا", "12"]
    assert tokens("שָׁלוֹם") == ["שלום"]
    assert tokens("ＡＢＣ１２　ｶﾞ") == ["abc12", "ガ"]
    assert tokens("Café STRASSE straße ΟΔΟΣ οδος") == ["café", "strasse", "strasse", "οδοσ", "οδοσ"]
    assert tokens("cafe\u0301") == tokens("café")
    assert index_text("A cat - it's 5 o'clock… “now” — é") == fold("A cat - it's 5 o'clock… “now” — é")


def test_forget_by_text_keeps_its_folding():
    mem = _open()
    mem.add_session(DATE, [("me", "שָׁלוֹם"), ("me", "שלום")], sid="s")
    assert mem.find_text("שָׁלוֹם") == ["s:00000"]
    mem.close()


# ------------------------------------------------------------------ estimate
def test_digits_beside_another_script_count_more():
    assert COUNT("我们今天很好 2023-05-01") > COUNT("我们今天很好") + COUNT(" 2023-05-01")
    english = "we met at the café → 2023-05-01 – and it was done by the end of the day"
    assert COUNT(english) == math.ceil(len(english) / 3.5)


def test_a_stray_character_changes_an_english_text_little():
    english = "[memory] me @ 2023-05-01 (#12)\n  we moved on 2023-04-30 and paid 1250 for it\n" * 200
    for stray in ("\u2764\ufe0f", "\u4f60\u597d", "\u2615", "\U0001f468\u200d\U0001f373"):
        assert COUNT(english + stray) - COUNT(english) <= 4, ascii(stray)


def test_estimate_of_english_is_unchanged():
    for text in ("a", "Hello there, how are you?" * 9, "x = {'a': [1, 2]}\n" * 5,
                 "“Quoted” — it’s 5 → 6 … we met at the café near the station and talked about the whole quarter of the "
                 "year, then walked home together and planned the next visit for the spring 🎉"):
        assert COUNT(text) == math.ceil(len(text) / 3.5), text


def test_estimate_of_other_scripts_is_higher():
    assert COUNT("我" * 100) == 100
    assert COUNT("한" * 70) > 55 and COUNT("ก" * 70) > 35 and COUNT("ש" * 70) > 40
    assert COUNT("Привет, как у тебя дела сегодня вечером?") > math.ceil(40 / 3.5)


def test_estimate_adds_up():
    rnd = random.Random(2)
    chars = ALPHABET + "ąćřşğ🎉abcdefgh123        "
    for _ in range(5_000):
        a, b = ("".join(rnd.choice(chars) for _ in range(rnd.randint(0, 40))) for _ in range(2))
        assert COUNT(a) >= math.ceil(len(a) / 3.5)
        assert max(COUNT(a), COUNT(b)) <= COUNT(a + b)
        if not any(c.isdigit() for c in a + b):  # beside another script, a digit counts for more
            assert COUNT(a + b) <= COUNT(a) + COUNT(b)


def test_previous_turn_of_a_language_without_spaces_is_cut():
    assert len(_head("很" * 900)) == PREV_SPACELESS
    english = " ".join(f"word{i}" for i in range(40))
    assert _head(english) == " ".join(english.split()[:25])


# ------------------------------------------------- packs, the real tokenizer
def _gemma_tokenizer():
    root = modelhome.converted_dir("gemma-8", ["tokenizer.json"])
    if root is None:
        pytest.skip("no local gemma model")
    tokenizers = pytest.importorskip("tokenizers")
    tok = tokenizers.Tokenizer.from_file(str(root / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    return tok


@pytest.mark.parametrize("window", [4096, 8192])
@pytest.mark.parametrize("lang", ["zh", "ja", "th", "ar", "hi"])
def test_packs_stay_inside_the_window(lang, window):
    tok = _gemma_tokenizer()
    messages, asked = LANGUAGES[lang]
    rnd = random.Random(3)
    for compact in (False, True):
        mem = _open(window=window, compact_pack=compact)
        for s in range(40):  # far more than a window holds
            turns = [("me", " ".join(rnd.choice(messages) for _ in range(rnd.randint(1, 8)))) for _ in range(10)]
            mem.add_session(f"2023-{1 + s % 12:02d}-{1 + s % 28:02d}", turns, sid=f"s{s}")
        for question, _ in asked:
            text = mem.recall(question)
            real = len(tok.encode(text, add_special_tokens=False).ids)
            budget = mem.last_limbo._last_budget
            # headers are ASCII with digits, which the estimate counts as English: a little over
            # the budget is possible there, the window never
            assert 0 < real <= budget * 1.1 and real <= window, (real, budget, compact)
        mem.close()


# ---------------------------------------------------------------- older files
def _as_before(path):
    """Put the word index of a file back to what versions up to vB7 wrote."""
    db = sqlite3.connect(path)
    for nid, label, text in db.execute("SELECT id, label, text FROM nodes").fetchall():
        db.execute("UPDATE nodes_fts SET body = ? WHERE id = ?", (fold(f"{label} {label} {text}"), nid))
    db.execute("DELETE FROM meta WHERE key = 'words_gen'")
    db.commit()
    db.close()


def _bodies(path):
    db = sqlite3.connect(path)
    out = db.execute("SELECT rowid, id, body FROM nodes_fts ORDER BY rowid").fetchall()
    meta = dict(db.execute("SELECT key, value FROM meta").fetchall())
    db.close()
    return out, meta


def _written(path, messages):
    mem = _open(path, ram_index=False)
    mem.add_session(DATE, [("me", m) for m in messages], sid="s")
    mem.close()


@pytest.mark.parametrize("lang", ["zh", "th", "ko", "ar"])
def test_older_file_gets_the_new_index_on_open(lang, tmp_path):
    messages, asked = LANGUAGES[lang]
    path = tmp_path / "old.db"
    _written(path, messages)
    now = _bodies(path)[0]
    _as_before(path)
    assert _bodies(path)[0] != now
    one, two = _open(path, ram_index=False), _open(path, ram_index=False)
    for mem in (one, two):
        assert [_first(mem, q) for q, _ in asked] == [messages[i] for _, i in asked]
        mem.close()
    rows, meta = _bodies(path)
    assert sorted(rows) == sorted(now) and meta["words_gen"] == meta["gen"]


def test_older_english_file_is_not_rewritten(tmp_path):
    messages, _ = LANGUAGES["en"]
    path = tmp_path / "en.db"
    _written(path, messages)
    _as_before(path)
    rows, meta = _bodies(path)
    _open(path).close()
    after, stamped = _bodies(path)
    assert after == rows and stamped["gen"] == meta["gen"] and stamped["words_gen"] == meta["gen"]


def test_rows_of_an_older_version_are_found_again(tmp_path):
    messages, asked = LANGUAGES["zh"]
    path = tmp_path / "mixed.db"
    _written(path, messages)
    newer = _open(path, ram_index=False)  # open while the older version writes
    db = sqlite3.connect(path)  # what it leaves: a row in the old form and a higher change counter
    nid, label, text = db.execute("SELECT id, label, text FROM nodes WHERE id = 's:00001'").fetchone()
    db.execute("UPDATE nodes_fts SET body = ? WHERE id = ?", (fold(f"{label} {label} {text}"), nid))
    db.execute("UPDATE meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'gen'")
    db.commit()
    db.close()
    newer.add_session(DATE, [("me", "另一条消息")], sid="t")  # its own write must not hide the old row
    newer.close()
    mem = _open(path, ram_index=False)
    assert _first(mem, asked[1][0]) == messages[1]
    meta = _bodies(path)[1]
    assert meta["words_gen"] == meta["gen"]
    mem.close()


def test_a_busy_english_file_still_opens(tmp_path):
    path = tmp_path / "busy.db"
    store = SQLiteLTM(path, "x")
    store.close()
    db = sqlite3.connect(path)
    db.execute("DELETE FROM meta WHERE key = 'words_gen'")
    db.commit()
    db.close()
    other = sqlite3.connect(path, isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    try:
        SQLiteLTM(path, "x").close()
    finally:
        other.execute("ROLLBACK")
        other.close()
