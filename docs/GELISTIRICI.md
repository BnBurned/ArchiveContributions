# Geliştirici rehberi

## Klasörler

| Yol | İçerik |
|---|---|
| `archive/vb2.py`, `vb2_model.json` | vB2'nin ayarları, modülü ve sıralayıcı modeli |
| `archive/limbo/` | Aday toplama, puanlama, paketleme, konuşmacı önceliği (`speaker.py`), sıralayıcı (`ltr.py`) |
| `archive/ltm/` | Uzun süreli hafıza: bellek ve SQLite depoları, BM25 (`textrank.py`) |
| `archive/stm/` | Kısa süreli hafıza |
| `archive/embed/` | Embedding modelleri |
| `archive/context/` | Bütçe, metin gösterimi, hafıza araçları |
| `archive/contracts.py` | Ortak veri türleri ve `LimboConfig` |
| `evals/`, `scripts/` | Benchmark kodu ve veri indirme |
| `tests/` | Testler |

`VB2Memory` → `MemorySystem` → `Limbo` ve depo. Bütün ayarlar `archive/vb2.py` içindeki `CONFIG` ve `BM25` değerlerindedir. Yeni özellikler `MemorySystem` içinde varsayılan olarak kapalıdır; vB2 bunları kendisi açar.

## Testler

```bash
python -m pytest -m "not slow"
```

`slow` işaretli testler model dosyası ister.
