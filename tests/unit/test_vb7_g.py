"""Dates, question periods and autopreset in other languages (archive/datelang.py)."""
from datetime import date, datetime

import pytest

from archive import autopreset as AP
from archive import datelang, datesearch as DS
from archive.dates import DAY, MONTH, WEEK, annotate, find

MON = date(2023, 5, 8)  # a Monday
NOW = datetime.fromisoformat("2023-05-08T12:00:00+00:00")

# language: (yesterday, last week, 3 days ago, a full date), each in a sentence; None = not read
CASES = {
    "de": ("Ich war gestern im Kino und es war schön.", "Wir haben das letzte Woche gemacht.",
           "Das war vor 3 Tagen.", "Er kam am 3. Mai 2023 an."),
    "fr": ("Je suis allé au cinéma hier avec mon frère.", "Nous l'avons fait la semaine dernière.",
           "C'était il y a 3 jours.", "Il est arrivé le 3 mai 2023."),
    "es": ("Ayer fui al cine con mi hermano.", "Lo hicimos la semana pasada.", "Fue hace 3 días.",
           "Llegó el 3 de mayo de 2023."),
    "it": ("Ieri sono andato al cinema con mio fratello.", "L'abbiamo fatto la settimana scorsa.",
           "È successo 3 giorni fa.", "È arrivato il 3 maggio 2023."),
    "pt": ("Ontem eu fui ao cinema com meu irmão.", "Fizemos isso na semana passada.", "Foi há 3 dias.",
           "Ele chegou em 3 de maio de 2023."),
    "nl": ("Gisteren ben ik naar de film geweest.", "We hebben dat vorige week gedaan.",
           "Het was 3 dagen geleden.", "Hij kwam op 3 mei 2023 aan."),
    "pl": ("Wczoraj byłem w kinie z bratem.", "Zrobiliśmy to w zeszłym tygodniu.", "To było 3 dni temu.",
           "Przyjechał 3 maja 2023."),
    "ru": ("Вчера я ходил в кино с братом.", "Мы сделали это на прошлой неделе.", "Это было 3 дня назад.",
           "Он приехал 3 мая 2023 г."),
    "uk": ("Учора я ходив у кіно з братом.", "Ми зробили це минулого тижня.", "Це було 3 дні тому.",
           "Він приїхав 3 травня 2023 р."),
    "tr": ("Dün sinemaya gittim.", "Bunu geçen hafta yaptık.", "3 gün önce oldu.",
           "3 Mayıs 2023 tarihinde geldi."),
    "ar": ("ذهبت أمس إلى السينما مع أخي.", "فعلنا ذلك الأسبوع الماضي.", "كان ذلك قبل ٣ أيام.",
           "وصل في ٣ مايو ٢٠٢٣."),
    "he": ("אתמול הלכתי לקולנוע עם אחי.", None, "זה היה לפני 3 ימים.", "הוא הגיע ב-3 במאי 2023."),
    "fa": ("دیروز با برادرم به سینما رفتم.", "ما هفتهٔ گذشته این کار را کردیم.", "این ۳ روز پیش بود.",
           "او در ۳ مه ۲۰۲۳ رسید."),
    "hi": (None, None, "यह 3 दिन पहले हुआ था।", "वह 3 मई 2023 को आया।"),
    "bn": ("আমি গতকাল সিনেমায় গিয়েছিলাম।", None, "এটি ৩ দিন আগে হয়েছিল।", "তিনি ৩ মে, ২০২৩ তারিখে এসেছিলেন।"),
    "th": ("เมื่อวานฉันไปดูหนังกับพี่ชาย", "เราทำสิ่งนั้นเมื่อสัปดาห์ที่แล้ว", "เรื่องนั้นเกิดขึ้น 3 วันที่ผ่านมา",
           "เขามาถึงวันที่ 3 พฤษภาคม 2566"),
    "vi": ("Hôm qua tôi đi xem phim với anh trai.", "Chúng tôi đã làm việc đó tuần trước.",
           "Chuyện đó xảy ra 3 ngày trước.", "Anh ấy đến vào ngày 3 tháng 5, 2023."),
    "id": ("Kemarin saya pergi ke bioskop dengan kakak.", "Kami melakukannya minggu lalu.",
           "Itu terjadi 3 hari yang lalu.", "Dia tiba pada 3 Mei 2023."),
    "zh": ("我昨天和哥哥去看电影了。", "我们上周做了这件事。", "那是3天前的事。", "他于2023年5月3日到达。"),
    "ja": ("昨日、兄と映画を見ました。", "先週それをしました。", "それは3日前のことです。", "彼は2023年5月3日に到着しました。"),
    "ko": ("어제는 형과 영화를 봤어요.", "우리는 지난주에 그것을 했어요.", "그건 3일 전의 일이에요.",
           "그는 2023년 5월 3일에 도착했어요."),
    "sv": ("Igår gick jag på bio med min bror.", "Vi gjorde det förra veckan.", "Det var för 3 dagar sedan.",
           "Han kom den 3 maj 2023."),
    "fi": ("Eilen kävin elokuvissa veljeni kanssa.", "Teimme sen viime viikolla.",
           "Se tapahtui 3 päivää sitten.", "Hän saapui 3. toukokuuta 2023."),
    "el": ("Χθες πήγα σινεμά με τον αδελφό μου.", "Το κάναμε την προηγούμενη εβδομάδα.",
           "Έγινε πριν από 3 ημέρες.", "Έφτασε στις 3 Μαΐου 2023."),
    "sw": ("Jana nilikwenda sinema na kaka yangu.", "Tulifanya hivyo wiki iliyopita.",
           "Ilitokea siku 3 zilizopita.", "Alifika tarehe 3 Mei 2023."),
}
EXPECTED = (
    (date(2023, 5, 7), DAY), (date(2023, 5, 1), WEEK), (date(2023, 5, 5), DAY), (date(2023, 5, 3), DAY),
)  # fmt: skip


@pytest.mark.parametrize("lang", sorted(CASES))
def test_each_language(lang):
    for sentence, (day, grain) in zip(CASES[lang], EXPECTED, strict=True):
        if sentence is None:
            continue
        refs = find(sentence, MON)
        assert [(r.day, r.grain) for r in refs] == [(day, grain)], (sentence, refs)
        assert not refs[0].uncertain, sentence


# ordinary sentences: no date may be read in them
NOTHING = [
    # words that are a date word in another language
    "I sat by the mar with my dad.", "Leo and Jana may come, they said.", "Dan and Ben are in Bihar.",
    "Hier ist mein Haus und das ist gut.", "Ich sehe die Katze am Morgen.", "Guten Morgen!",
    "Por la mañana me gusta el café.", "Der Morgen war schön.",
    # no date at all
    "Das Wetter ist schön und wir sind froh.", "Je n'ai pas de chien.", "No tengo perro en casa.",
    "Non ho un cane.", "Eu não tenho cachorro.", "Ik heb geen hond.", "Nie mam psa w domu.",
    "У меня нет собаки.", "У мене немає собаки.", "Köpeğim yok ama kedim var.", "ليس عندي كلب.",
    "אין לי כלב.", "من سگ ندارم.", "मेरे पास कुत्ता नहीं है।", "আমার কুকুর নেই।", "ฉันไม่มีหมา",
    "Tôi không có con chó nào.", "Saya tidak punya anjing.", "我家没有狗。", "犬は飼っていません。",
    "저는 개가 없어요.", "Jag har ingen hund.", "Minulla ei ole koiraa.", "Δεν έχω σκύλο.", "Sina mbwa.",
    # Hindi कल is yesterday and tomorrow
    "मैं कल आऊंगा।", "कला अच्छी है।",
    # a date word inside another word
    "他以前天天来。", "说明天气情况。", "聪明天真的孩子。", "오늘날 사람들은 바쁘다.",
]


@pytest.mark.parametrize("sentence", NOTHING)
def test_no_false_hits(sentence):
    refs = [r for r in find(sentence, MON) if not r.uncertain]
    assert refs == [], (sentence, [sentence[r.start : r.end] for r in refs])


NEAR_MISS = [
    # a tempting word per language: a duration, a morning, a month or weekday used otherwise
    "Wir bleiben für 3 Tage in Berlin und das ist gut.", "Nous restons pour 3 jours à Lyon.",
    "Nos quedamos por 3 días en la ciudad.", "Restiamo per 3 giorni a Roma.", "Ficamos por 3 dias na cidade.",
    "We blijven 3 dagen in de stad.", "Zostajemy na 3 dni w mieście.", "Мы остаёмся на 3 дня в городе.",
    "Ми залишаємося на 3 дні в місті.", "Şehirde 3 gün kalacağız, pazar günü de açık.", "سنبقى ٣ أيام في المدينة.",
    "נשאר 3 ימים בעיר.", "ما ۳ روز در شهر می‌مانیم.", "हम 3 दिन शहर में रहेंगे।", "আমরা ৩ দিন শহরে থাকব।", "เราจะอยู่ 3 วัน",
    "Chúng tôi ở lại 3 ngày.", "Kami tinggal selama 3 hari di kota.", "我们在城里住3天。", "町に3日間滞在します。", "도시에 3일 동안 머물 거예요.",
    "Vi stannar i 3 dagar i staden.", "Viivymme 3 päivää kaupungissa.", "Θα μείνουμε 3 ημέρες στην πόλη.",
    "Tutakaa siku 3 mjini.",
]
# only part of a quantity: nothing is written
QUANTITY = [
    "vor 2 Jahren und 3 Monaten", "il y a 2 ans et demi", "hace 2 años y medio", "há 2 anos e meio",
    "πριν από 2 χρόνια και 3 μήνες", "قبل ٣ سنوات ونصف", "2 jaar en 3 maanden geleden", "2年3个月前",
    "2 yıl 3 ay önce", "bir buçuk yıl önce", "2 года и 3 месяца назад",
]


@pytest.mark.parametrize("sentence", NEAR_MISS + QUANTITY)
def test_nothing_is_written(sentence):
    assert annotate(sentence, MON) == sentence


def test_an_english_text_is_never_read_as_another_language():
    for t in ("The hier and the gestern of it, what did you say about them?",
              "We were at the Jana and Leo show with the dan and the mar."):
        assert find(t, MON) == []


def test_a_date_that_does_not_say_the_year_or_the_direction_is_not_written():
    assert annotate("Wir treffen uns am 3. Mai.", MON) == "Wir treffen uns am 3. Mai."
    assert annotate("Das ist in 3 Tagen erledigt.", MON) == "Das ist in 3 Tagen erledigt."
    assert [r.uncertain for r in find("Wir treffen uns am 3. Mai.", MON)] == [True]
    assert find("令和5年5月3日に会いました。", MON) == []  # an era year: no half date


def test_annotation_is_written_after_the_phrase():
    assert annotate("Ich war gestern dort und es war gut.", MON) == "Ich war gestern [2023-05-07] dort und es war gut."
    assert annotate("我昨天去了。", MON) == "我昨天 [2023-05-07]去了。"
    assert annotate("İzmir'e dün taşındım.", MON) == "İzmir'e dün [2023-05-07] taşındım."


@pytest.mark.parametrize(
    ("question", "since", "until"),
    [
        ("Was haben wir letzte Woche besprochen?", date(2023, 5, 1), date(2023, 5, 7)),
        ("Geçen hafta ne konuştuk?", date(2023, 5, 1), date(2023, 5, 7)),
        ("Was war im Mai 2022 los?", date(2022, 5, 1), date(2022, 5, 31)),
        ("Was ist im Jahr 2022 passiert?", date(2022, 1, 1), date(2022, 12, 31)),
        ("Что мы обсуждали в марте?", None, None),  # the locative is not in the CLDR
        ("2022年3月我们聊了什么？", date(2022, 3, 1), date(2022, 3, 31)),
        ("지난주에 우리는 무슨 얘기를 했지?", date(2023, 5, 1), date(2023, 5, 7)),
    ],
)
def test_periods_of_questions(question, since, until):
    p = DS.resolve(question, NOW, mode="filter")
    if since is None:
        assert p is None
        return
    assert (p.since, p.until) == (since, until), p
    assert p.mode == "boost"  # connectors are English only: never a hard limit


def test_callers_bounds_and_english_filter():
    p = DS.resolve("Was war los?", NOW, since="2023-01-01", until="2023-02-01", mode="filter")
    assert (p.since, p.mode) == (date(2023, 1, 1), "filter")
    assert DS.resolve("What did we discuss last week?", NOW, mode="filter").mode == "filter"


@pytest.mark.parametrize(
    "question",
    ["Was haben wir gestern gemacht?", "Dün ne yaptık?", "我们昨天做了什么？", "어제 우리 뭐 했지?", "Что было вчера?"],
)
def test_autopreset_sees_time_words_of_other_languages(question):
    assert AP.features(question, 8192, None).temporal


def test_autopreset_is_neutral_without_date_words():
    for q in ("Wo wohnt Ada?", "Ada nerede yaşıyor?", "阿达住在哪里？", "Where does Ada live?"):
        f = AP.features(q, 8192, None)
        assert not f.temporal and not f.inference


def test_the_data_is_not_loaded_for_english():
    datelang.data.cache_clear()
    find("What did you do with the dog yesterday? I walked it.", MON)
    assert datelang.data.cache_info().currsize == 0


def test_the_licence_of_the_data_ships():
    text = (datelang.DATA.parent / "licenses" / "UNICODE_LICENSE.txt").read_text(encoding="utf-8")
    assert "UNICODE LICENSE V3" in text and datelang.DATA.stat().st_size < 300_000


def test_month_grain_of_a_written_month():
    assert [(r.day, r.grain) for r in find("Wir waren im März 2022 dort.", MON)] == [(date(2022, 3, 1), MONTH)]
