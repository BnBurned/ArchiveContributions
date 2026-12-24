"""vB7: places that knew only English and Turkish: file questions, legacy text encodings, OCR, messages."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import vb42_util as U  # noqa: E402

from archive.files import encoding, intent
from archive.files import text as T
from archive.files.recall import asks_photo, refers_to_file

LEGACY = [
    ("cp1252", "Café à côté de la forêt : l'été fut très agréable, voilà une anecdote déjà célèbre."),
    ("cp1252", "Die Größe der Gärten überraschte uns; schöne Grüße aus Österreich, bis früh."),
    ("cp1252", "Mañana el niño comerá jamón en la estación; ¿quién vendrá también? ¡Qué alegría!"),
    ("cp1252", "Não há informação sobre a reunião de amanhã, então é só à tarde."),
    ("cp1252", "Räksmörgåsen på bordet är väldigt god, sade förmannen i går."),
    ("cp1252", "Plain “quoted” text – with a dash and 20 € only."),
    ("cp1254", "Toplantı şimdi başlıyor, ağaçların altında çay içeceğiz; İstanbul’da yağmur yağıyor."),
    ("cp1250", "Zażółć gęślą jaźń — następnie pójdziemy do łąki, żeby odpocząć."),
    ("cp1250", "Příliš žluťoučký kůň úpěl ďábelské ódy, řekněte mi, kdy přijdete."),
    ("cp1250", "Árvíztűrő tükörfúrógép, köszönöm szépen a segítséget, viszontlátásra."),
    ("cp1251", "Вчера мы ходили в парк и долго разговаривали о поездке на море."),
    ("cp1251", "Вчора ми ходили до парку і довго розмовляли про поїздку."),
    ("cp1253", "Χθες πήγαμε στο πάρκο και μιλήσαμε πολύ για το ταξίδι στη θάλασσα."),
    ("cp1255", "אתמול הלכנו לפארק ודיברנו הרבה על הטיול לים."),
    ("cp1256", "امس ذهبنا الى الحديقة وتحدثنا كثيرا عن الرحلة الى البحر."),
    ("cp874", "เมื่อวานเราไปที่สวนสาธารณะและคุยกันเรื่องการเดินทางไปทะเล"),
    ("cp932", "昨日は公園に行って、海への旅行についてたくさん話しました。"),
    ("euc_jp", "昨日は公園に行って、海への旅行についてたくさん話しました。"),
    ("gb18030", "昨天我们去了公园，聊了很多关于去海边旅行的事情。"),
    ("big5", "昨天我們去了公園，聊了很多關於去海邊旅行的事情。"),
    ("cp949", "어제 우리는 공원에 가서 바다 여행에 대해 많은 이야기를 나누었다."),
    ("utf-16-le", "Plain notes without a byte order mark.\nSecond line."),
    ("utf-8", "Toplantı, встреча, 会議"),
]


@pytest.mark.parametrize("codec,sentence", LEGACY)
def test_legacy_encodings(codec, sentence):
    text, enc, sure = T.decode_text(sentence.encode(codec))
    assert text == sentence, (enc, text)


def test_a_cut_file_is_still_utf8():
    raw = ("é" * 100).encode()[:-1]
    assert T.decode_text(raw, whole=False)[:2] == ("é" * 99, "utf-8")


def test_an_unsure_encoding_warns(tmp_path):
    (tmp_path / "a.txt").write_bytes(bytes(range(0xC0, 0x100)) * 3 + b" \xc0\xc1\xc2 \xd7\xf7")
    got = T.extract_text_file(tmp_path / "a.txt")
    assert any("guessed" in w for w in got.warnings)
    (tmp_path / "b.txt").write_bytes("Die Größe überraschte uns.".encode("cp1252"))
    assert T.extract_text_file(tmp_path / "b.txt").warnings == []


def test_english_file_questions_stay_word_based():
    assert refers_to_file("What is in the file?") and asks_photo("Show me the photo")
    assert not refers_to_file("What is my dog's name?")

    class Gemma:
        embedder_id = "embeddinggemma-300m@x:768"

    assert not intent.usable(Gemma(), "What did I say about it?")
    assert intent.usable(Gemma(), "Was steht in dem Dokument?")
    assert not intent.usable(object(), "Was steht in dem Dokument?")


def test_no_turkish_word_lists_remain():
    from archive.files import recall
    from archive.files.store import _TextIndex
    from archive.vb42 import KIND_WORDS

    words = " ".join([*recall.FILE_WORDS, *recall.FILE_STEMS, *recall.PHOTO_WORDS, *_TextIndex.STOP, *KIND_WORDS.values()])
    assert words.isascii()


@pytest.mark.skipif(not os.environ.get("ARCHIVE_MODEL_GEMMA_8_DIR"), reason="needs the EmbeddingGemma model")
@pytest.mark.parametrize("about_file,about_photo,plain", [
    ("Was steht in dem Dokument, das ich hochgeladen habe?", "Zeig mir das Foto vom Strand", "Wie heißt mein Hund?"),
    ("Que dit le fichier que j'ai envoyé ?", "Qu'est-ce qu'on voit sur l'image ?", "Quand suis-je allé chez le dentiste ?"),
    ("我上传的文件里写了什么？", "给我看看海滩的照片", "我的狗叫什么名字？"),
    ("Что написано в файле, который я загрузил?", "Покажи фото с пляжа", "Куда мы едем летом?"),
    ("내가 올린 파일에 뭐라고 적혀 있어?", "해변 사진 보여 줘", "내 강아지 이름이 뭐야?"),
])  # fmt: skip
def test_the_vector_of_a_question_tells_a_file_question(about_file, about_photo, plain):
    from archive.embed import embed_queries
    from archive.embed.gemma import GemmaEmbedder

    e = GemmaEmbedder()
    got = [intent.judge(e, embed_queries(e, [q])[0]) for q in (about_file, about_photo, plain)]
    assert [g[0] for g in got] == [True, True, False] and got[1][1]


def test_text_the_recogniser_cannot_read():
    from archive.files.ocr import unreadable

    assert not unreadable(720, 50, "The quarterly report is due on Friday.", 0.99)
    assert not unreadable(60, 50, "", 0.2)  # too short to tell
    assert unreadable(780, 50, "   ", 0.99)  # Cyrillic comes out as spaces
    assert unreadable(660, 50, " ρμηναα ανα πρτ", 0.79)
    assert unreadable(900, 50, "USs UUs U  U", 0.45)


@pytest.mark.parametrize("line,warned", [
    ("The quarterly report is due on Friday.", False), ("Voilà un été très agréable à côté", False),
    ("Zażółć gęślą jaźń na łące", False), ("Квартальный отчет нужно сдать в пятницу", True),
    ("季度报告必须在星期五之前提交", True), ("التقرير الفصلي مطلوب يوم الجمعة", True), ("분기 보고서는 금요일까지 제출해야 합니다", True),
])  # fmt: skip
def test_pictures_with_other_scripts_warn(line, warned, monkeypatch):
    from archive.files import ocr
    from archive.files.limits import DEFAULT

    font = Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf")
    if not (font.is_file() and U.have_models("ocr")):
        pytest.skip("needs the OCR model and a font with many scripts")
    monkeypatch.setenv("ARCHIVE_MODELS_DIR", str(U.MODELS))
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (1000, 120), "white")
    ImageDraw.Draw(img).text((20, 40), line, fill="black", font=ImageFont.truetype(str(font), 36))
    out = ocr.from_array(np.asarray(img), DEFAULT, None, "image")
    assert bool(out.warnings) == warned, (out.warnings, [s.text for s in out.segments])


CONTRACT = ("Short rental contract. Rent is 850 euros per month, due on the 5th. The contract ends on 30 June 2027. "
            "Pets are not allowed. The deposit is two months of rent.")
SOUP = "Lentil soup recipe. Fry one onion and a carrot, add red lentils and water, simmer for twenty minutes."


@pytest.mark.skipif(not os.environ.get("ARCHIVE_MODEL_GEMMA_8_DIR"), reason="needs the EmbeddingGemma model")
@pytest.mark.parametrize("preset,window", [("gemma", 8192), ("max_recall_16k", 16384)])
def test_a_detail_of_an_english_file_is_found_from_other_languages(tmp_path, preset, window):
    from archive.vb7 import Archive

    m = Archive.open(str(tmp_path / "m.db"), window=window,
                     config={"preset": preset, "embedder": "gemma", "files": True, "files_text": True})
    m.add_session("2026-12-01", [("Ada", "I planted tomatoes today."), ("Ada", "The bus was late again.")], sid="s1")
    for name, text in (("scan_0412.txt", CONTRACT), ("notes_b.txt", SOUP)):
        (tmp_path / name).write_text(text)
        m.add_file(str(tmp_path / name), date="2026-11-20")
    for q in ("Dosyada evcil hayvanlar hakkında ne yazıyor?", "ماذا يقول الملف عن الحيوانات الأليفة؟",
              "¿Qué dice el archivo sobre las mascotas?", "Что в файле написано о животных?"):
        assert "[file scan_0412.txt" in str(m.recall(q, now="2026-12-19")), q
    for q in ("Wann kam der Bus?", "¿Qué planté hoy?", "Что я посадил сегодня?"):
        assert "[file" not in str(m.recall(q, now="2026-12-19")), q
    m.close()
