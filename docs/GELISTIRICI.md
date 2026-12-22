# Geliştirici rehberi

## Klasörler

| Yol | İçerik |
|---|---|
| `archive/vb41.py`, `vb41_cli.py` | Ana giriş ve komut satırı |
| `archive/vb5.py` | vB5'in giriş noktası; `vb43.py` üzerine kurulur |
| `archive/vb43.py`, `nomatch.py`, `datesearch.py`, `updates.py` | "Bilmiyorum" uyarısı, tarihe göre arama, güncel bilgi işareti |
| `archive/vb42.py`, `archive/files/` | Dosya desteği; kapalıyken hiç yüklenmez |
| `archive/vb3_aio.py`, `vb3_aio.toml` | Anahtarlar, hazır ayarlar ve hafızanın asıl kodu |
| `archive/embed/potion_lean.py` | Az RAM kullanan potion yükleyicisi |
| `archive/textsplit.py`, `ctxindex.py` | Uzun mesajı bölme ve indeks metni |
| `archive/aio_presets.py` | Amaca göre hazır ayarların verisi |
| `archive/aio2.py` | Reranker seviyeleri ve model klasörleri |
| `archive/limbo/compact.py` | Kısa paket ve komşu mesajlar |
| `archive/models.py`, `modelhome.py` | Model kataloğu, indirme, model klasörü |
| `archive/autopreset.py` | Soruya ve cihaza göre seçim, `cascade` |
| `archive/resources.py`, `resources_reference.json` | RAM ve süre denetimi, `calibrate` |
| `archive/vb3.py`, `vb3_potion.py`, `vb3_gemma.py` | Sabit ayarlı sürümler |
| `archive/limbo/` | Aday toplama, puanlama, paketleme, konuşmacı önceliği, öğrenilmiş sıralayıcı |
| `archive/ltm/` | Uzun süreli hafıza: bellek ve SQLite depoları, BM25 |
| `archive/stm/` | Kısa süreli hafıza |
| `archive/embed/` | Embedding modelleri |
| `archive/context/` | Bütçe, metin gösterimi, hafıza araçları |
| `archive/dates.py` | Göreli tarihleri çözme |
| `archive/rerank.py` | Cross-encoder |
| `archive/contracts.py` | Ortak veri türleri ve `LimboConfig` |
| `evals/` | Benchmark kodu |
| `tests/` | Testler |

## Çağrı zinciri

`Archive`, `archive/vb3_aio.py` içindeki asıl hafıza sınıfının sürüm adını taşıyan halidir.

`Archive` → `VB3Memory` → `VB2Memory` → `MemorySystem` → `Limbo` ve depo.

`Archive` ayarları `LimboConfig` ve depo seçeneklerine çevirir. Kayıt `VB3Memory.add_session`, arama `VB2Memory.load` içindedir; her özellik için ayrı bir arama yolu yoktur.

## Testler

```bash
python -m pytest -m "not slow"
```

```bash
python -m ruff check .
```

`slow` işaretli testler model dosyası ister.

## Yeni anahtar eklemek

1. Davranışı `LimboConfig` içine, kapalı varsayılanla ekleyin.
2. `archive/vb3_aio.py` içindeki `SWITCHES` tablosuna adını, türünü, varsayılanını ve sınıfını yazın.
3. `build_config` içinde yeni anahtarı `LimboConfig` alanına bağlayın.
4. Birlikte kullanılamayacağı ayarlar varsa `check_combination` içine ekleyin.
5. `archive/vb3_aio.toml` dosyasına açıklamasıyla bir satır ekleyin; `init` bu dosyayı kullanır.
6. İki test yazın: kapalıyken çıktının değişmediğini ve açıkken gerçekten etki ettiğini gösterin.

## Yeni preset eklemek

`archive/aio_presets.py` içinde `PRESET_SETTINGS` sözlüğüne ayarları, `PRESET_INFO` sözlüğüne amacını ve önerilen pencereyi ekleyin.

## Yeni embedding modeli eklemek

Model nesnesi `embed(metinler)` ve benzersiz bir `embedder_id` sağlamalıdır. Soru ve mesaj için ayrı istem kullanan modeller `embed_query` de tanımlar. Dosyaları indirilebilsin diye modeli sabit revizyon ve sağlama kodlarıyla `archive/models.py` kataloğuna da ekleyin. Modeli `archive/embed/__init__.py` içindeki `get_embedder` fonksiyonuna ve `EMBEDDER_NAMES` tablosuna ekleyin.

## Kurallar

- Yeni özellik varsayılanda kapalı gelir.
- Eksik model sessizce başka modelle değiştirilmez, hata verilir.
- Ayarlar geliştirme verisinde seçilir, test verisi yalnız son değerlendirme içindir.
