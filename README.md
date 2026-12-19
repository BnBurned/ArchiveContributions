# Archive vB3.gemma

> **Bu sürüm ne?**
>
> | | |
> |---|---|
> | **Model** | EmbeddingGemma 300M (`onnx-community/embeddinggemma-300m-ONNX`): cümlenin bütününe bakan, daha güçlü embedding modeli. Mesajları ve soruyu anlamlarına göre eşleştirir |
> | **Ne için** | Doğru mesajı bulmanın süreden önemli olduğu işler |
> | **Farkı** | v7 tabanı + BM25 + konuşmacı önceliği, ayarlar sabit. vB3.potion ile aynı tarif, daha güçlü ama daha yavaş model |
>
> **Lisans:** Tüm hakları saklıdır, izinsiz kullanılamaz. Bkz. [LICENSE](LICENSE).

Archive, yapay zekâ ajanları için bir hafıza sistemidir. Geçmiş konuşmaları saklar; yeni bir soru gelince gereken mesajları bulur ve modelin bağlam penceresine sığan bir metin olarak verir. Kayıtta ve aramada dil modeli çağırmaz.

**vB3.gemma** sabit ayarlı bir sürümdür: cümle anlamına duyarlı EmbeddingGemma modelini kullanır. potion sürümünden daha yavaştır. Modelin [kullanım koşullarını](https://ai.google.dev/gemma/terms) indirmeden önce okuyun.

## Hızlı başlangıç

Python 3.11 veya üstü gerekir.

```bash
python3 -m venv env
env/bin/pip install -e ".[dev,embed]"
env/bin/python -m archive.models download gemma
```

```python
from archive.vb3_gemma import VB3GemmaMemory

mem = VB3GemmaMemory.open("hafiza.sqlite3", window=8192)
mem.add_session("2023-05-08", [
    ("Ada", "I finally adopted a cat yesterday!"),
    ("Can", "That's great, what is the name?"),
    ("Ada", "Pamuk. She is white and very shy."),
])
print(mem.recall("What is the name of Ada's cat?"))
mem.close()
```

## İçindeki özellikler

| Özellik | Ne yapar |
|---|---|
| Anlam araması | Farklı kelimelerle söylenmiş benzer mesajları bulur |
| BM25 | Sorudaki kelimeleri içeren mesajları öne alır |
| Konuşmacı önceliği | Soruda adı geçen kişinin mesajlarını yükseltir |
| Graf | Bulunan mesajın öncesine, sonrasına ve oturumuna bakar |
| Tarih çözme | "yesterday" gibi sözlerin yanına tarihi yazar |
| Hesaplı paketleme | Metni token bütçesine sığdırır |

## Yapabildikleri

`open`, `add_session`, `recall`, `load` ve `close`. Ayar değiştirmek, hazır ayar kullanmak veya yeniden indekslemek isterseniz aynı pakette bulunan `AIOMemory` modülünü kullanın; iki modülün dosyaları birbirinin yerine açılamaz.

## Belgeler

| Belge | İçerik |
|---|---|
| [Kurulum](docs/KURULUM.md) | Gereksinimler, model indirme, internetsiz cihaz |
| [Kullanım](docs/KULLANIM.md) | Kaydetme, arama, modele bağlama |
| [Nasıl çalışır?](docs/NASIL-CALISIR.md) | Katmanlar ve bir sorunun izlediği yol |
| [Sorun giderme](docs/SORUN-GIDERME.md) | Hata mesajları ve sınırlar |
| [Ayarlar](docs/AYARLAR.md), [Hazır ayarlar](docs/HAZIR-AYARLAR.md) | Yalnız `AIOMemory` için |
| [Geliştirici rehberi](docs/GELISTIRICI.md) | Klasörler ve testler |

## Köken ve lisans

**Tüm hakları saklıdır.** Hak sahiplerinin yazılı izni olmadan kişisel kullanım dahil hiçbir amaçla kullanılamaz, kopyalanamaz veya dağıtılamaz. Ayrıntı: [LICENSE](LICENSE).

Temel, [BL4z3es/Archive](https://github.com/BL4z3es/Archive/tree/2204a) projesidir. Modellerin kendi lisansları [Kurulum](docs/KURULUM.md) sayfasındadır.
