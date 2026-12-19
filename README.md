# Archive vB2

> ⚠️ **Bu eski versiyondur.** Yeni kullanım için vB3 sürümlerine bakın: [vB3.potion](https://github.com/BnBurned/ArchiveContributions/tree/vB3.potion), [vB3.gemma](https://github.com/BnBurned/ArchiveContributions/tree/vB3.gemma), [vB3.AIO](https://github.com/BnBurned/ArchiveContributions/tree/vB3.AIO), [vB3.AIO.2](https://github.com/BnBurned/ArchiveContributions/tree/vB3.AIO.2), [vB3.AIO.autopreset](https://github.com/BnBurned/ArchiveContributions/tree/vB3.AIO.autopreset).

> **Bu sürüm ne?**
>
> | | |
> |---|---|
> | **Model** | potion (`minishlab/potion-multilingual-128M`): küçük, hızlı, çok dilli embedding modeli. Mesajları ve soruyu anlamlarına göre eşleştirir. Yanında, adayları sıralayan küçük bir öğrenilmiş model var |
> | **Ne için** | İsimli kişilerin günlük sohbetlerinde hızlı hafıza |
> | **Farkı** | Önceki nesil (v4 tabanlı). Bağlamlı indeksleme ve öğrenilmiş sıralayıcı açık, ayarlar sabit. vB3 sürümlerindeki tarih hesaplama yok |
>
> **Lisans:** Tüm hakları saklıdır, izinsiz kullanılamaz. Bkz. [LICENSE](LICENSE).

Archive, yapay zekâ ajanları için bir hafıza sistemidir. Geçmiş konuşmaları saklar; yeni bir soru gelince gereken mesajları bulur ve modelin bağlam penceresine sığan bir metin olarak verir.

Kayıtta ve aramada dil modeli çağırmaz. Her şey kendi bilgisayarınızda çalışır. Veriler tek bir SQLite dosyasında veya yalnızca bellekte durur.

**vB2** sabit ayarlı, hızlı bir sürümdür. Küçük ve çok dilli potion modelini, öğrenilmiş bir sıralayıcıyla birlikte kullanır.

## Hızlı başlangıç

Python 3.11 veya üstü gerekir. İlk çalıştırma embedding modelini indirir (yaklaşık 530 MB).

```bash
python3 -m venv env
env/bin/pip install -e ".[dev,embed]"
env/bin/python ornek_vb2.py
```

```python
from archive.vb2 import VB2Memory

mem = VB2Memory.open("hafiza.sqlite3", window=8192)
mem.add_session("2023-05-08", [
    ("Ada", "I finally adopted a cat yesterday!"),
    ("Can", "That's great, what is the name?"),
    ("Ada", "Pamuk. She is white and very shy."),
])
print(mem.recall("What is the name of Ada's cat?"))
mem.close()
```

`recall` bir metin döndürür. Bu metni sorudan önce modelinize verin; cevabı modeliniz yazar.

## İçindeki özellikler

| Özellik | Ne yapar |
|---|---|
| Anlam araması | Farklı kelimelerle söylenmiş benzer mesajları bulur |
| BM25 | Sorudaki kelimeleri içeren mesajları öne alır |
| Bağlamlı indeksleme | Kısa cevapları bulabilmek için arama metnine önceki mesajın başını ekler |
| Konuşmacı önceliği | Soruda adı geçen kişinin mesajlarını yükseltir |
| Graf | Bulunan mesajın öncesine, sonrasına ve oturumuna bakar |
| Öğrenilmiş sıralayıcı | Adayları küçük bir modelle yeniden sıralar |
| Paketleme | Metni token bütçesine sığdırır |

## Ne zaman vB2, ne zaman vB3?

| İhtiyaç | Sürüm |
|---|---|
| İsimli kişilerin günlük sohbeti, tek ve sabit ayar | vB2 |
| Uzun asistan cevapları, farklı türde veriler | vB3.potion veya vB3.AIO |
| "yesterday" gibi sözlerin tarihini hesaplamak | vB3 sürümleri |
| Özellikleri açıp kapatmak, küçük cihaz ayarları | vB3.AIO sürümleri |

## Belgeler

| Belge | İçerik |
|---|---|
| [Kurulum](docs/KURULUM.md) | Gereksinimler, model, internetsiz kullanım |
| [Kullanım](docs/KULLANIM.md) | Kaydetme, arama, modele bağlama |
| [Nasıl çalışır?](docs/NASIL-CALISIR.md) | Katmanlar ve bir sorunun izlediği yol |
| [Sorun giderme](docs/SORUN-GIDERME.md) | Hatalar ve sınırlar |
| [Geliştirici rehberi](docs/GELISTIRICI.md) | Klasörler ve testler |

## Köken ve lisans

**Tüm hakları saklıdır.** Hak sahiplerinin yazılı izni olmadan kişisel kullanım dahil hiçbir amaçla kullanılamaz, kopyalanamaz veya dağıtılamaz. Ayrıntı: [LICENSE](LICENSE).

Temel, [BL4z3es/Archive](https://github.com/BL4z3es/Archive/tree/2204a) projesidir. Embedding modeli `minishlab/potion-multilingual-128M` MIT lisanslıdır.
