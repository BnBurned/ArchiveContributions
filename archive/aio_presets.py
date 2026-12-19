"""Amaca göre hazır ayarlar. Yalnız veri: ad -> anahtar değerleri, amaç ve önerilen pencere.

archive/vb3_aio.py bunları PRESETS'e ekler; `python -m archive.vb3_aio presets` listeler.
Aynı ayara çıkan adlar bilerek aynıdır (max_recall = group_chat = multi_evidence = inference = gemma):
ad, işin amacını anlatır. Farklı embedder kullanan ayarlar arasında geçmek reindex ister.
"""

GEMMA = {"embedder": "gemma", "context_index": "off", "learned_ranker": False}  # = hazir ayar "gemma"
POTION = {"embedder": "potion", "context_index": "off", "split_long_turns": True, "learned_ranker": False}

SMALL = {"context_index": "off", "split_long_turns": True, "learned_ranker": False,
         "resolve_dates": False, "reranker": False}  # küçük kaynak ayarları: tarih çözümü ve reranker kapalı

PRESET_SETTINGS = {
    "nano": {**SMALL, "embedder": "hashing"},
    "micro": {**SMALL, "embedder": "potion-2m"},
    "small": {**SMALL, "embedder": "potion-8m"},
    "medium": {**SMALL, "embedder": "potion-32m"},
    "max_recall": dict(GEMMA),
    "max_recall_16k": {**GEMMA, "bm25": False, "speaker_prior": False},
    "longmemeval": dict(POTION),
    "fast": {**POTION, "resolve_dates": False},
    "group_chat": dict(GEMMA),
    "assistant_chat": {**POTION, "speaker_prior": False},
    "temporal": {**GEMMA, "bm25": False, "speaker_prior": False, "resolve_dates": True, "time_order": True},
    "multi_evidence": dict(GEMMA),
    "inference": dict(GEMMA),
}

PRESET_INFO = {
    "nano": dict(amac='En düşük kaynak: model dosyası yok (hashing gömme), tarih çözümü ve reranker kapalı; sınırlı donanım (ör. gömülü cihaz) için.', pencere='her pencere'),
    "micro": dict(amac='Çok küçük model (potion-base-2M, 7,6 MB), tarih çözümü ve reranker kapalı. İngilizce.', pencere='her pencere'),
    "small": dict(amac='Küçük model (potion-base-8M, 30 MB), tarih çözümü ve reranker kapalı. İngilizce.', pencere='her pencere'),
    "medium": dict(amac='Orta model (potion-retrieval-32M, 129 MB), tarih çözümü ve reranker kapalı. İngilizce.', pencere='her pencere'),
    "max_recall": dict(amac='4k/8k pencerede en yüksek recall (= gemma).', pencere='4096 / 8192'),
    "max_recall_16k": dict(amac="16k pencerede en yüksek recall: gemma, BM25 ve konuşmacı önceliği kapalı (= ekibin v7'si).", pencere='16384'),
    "longmemeval": dict(amac='Asistanla yapılmış uzun sohbet geçmişi: potion varsayılanı.', pencere='4096 / 8192 / 16384'),
    "fast": dict(amac='En düşük gecikme: potion, göreli tarih çözümü kapalı (resolve_dates).', pencere='her pencere'),
    "group_chat": dict(amac='İsimli konuşmacılar ve kısa mesajlar (grup sohbeti): gemma.', pencere='4096 / 8192'),
    "assistant_chat": dict(amac='Roller user/assistant, uzun yanıtlar: potion, konuşmacı önceliği kapalı (zaten hiç ateşlemez).', pencere='4096 / 8192 / 16384'),
    "temporal": dict(amac='Zaman soruları: gemma, BM25 ve konuşmacı önceliği kapalı, resolve_dates ve time_order açık.', pencere='16384'),
    "multi_evidence": dict(amac='Birden çok kanıt gerektiren sorular: gemma.', pencere='4096'),
    "inference": dict(amac='Çıkarım soruları: gemma.', pencere='4096'),
}
assert PRESET_SETTINGS.keys() == PRESET_INFO.keys()
