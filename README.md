# Archive vB5

**Yapımcı:** Yiğit Yanık (bnBurned)

vB5, vB4.3'ün bütün özelliklerini taşır ve bilinen hatalarını düzeltir. Ayarlar, hazır ayarlar ve dosya biçimi vB4.3 ile aynıdır. Ayrıntı: [vB5'te neler düzeldi?](docs/DEGISIKLIKLER.md)

> **Bu sürüm ne?**
>
> | | |
> |---|---|
> | **Model** | Seçilebilir: potion (varsayılan), EmbeddingGemma, küçük cihazlar için potion 2M / 8M / 32M veya modelsiz `hashing`. İsteğe bağlı reranker'lar |
> | **Ne için** | Tek paketle her kullanım: asistan, grup sohbeti, çok kullanıcılı sunucu, küçük cihaz |
> | **Farkı** | vB2, vB3.potion, vB3.gemma ve bütün AIO sürümlerinin yerini tutar. Üstüne güvenli kayıt, thread ve süreç desteği, kalıcı silme ve düzeltme, kullanıcı ayırma ekler. İsteğe bağlı olarak dosyaları da hatırlar. Cevabı bilmediğinde uyarabilir, tarihe göre arayabilir ve değişen bilgileri işaretleyebilir. Otomatik preset seçimi **deneyseldir** ve başta kapalıdır |
>
> **Lisans:** Tüm hakları saklıdır, izinsiz kullanılamaz. Bkz. [LICENSE](LICENSE).


Archive, yapay zekâ ajanları için bir hafıza sistemidir. Geçmiş konuşmaları saklar; yeni bir soru gelince gereken mesajları bulur ve modelin bağlam penceresine sığan bir metin olarak verir.

Kayıtta ve aramada dil modeli çağırmaz. Her şey kendi bilgisayarınızda çalışır. Veriler tek bir SQLite dosyasında veya yalnızca bellekte durur.

## Ne işe yarar?

Dil modelleri pencerelerine sığmayan konuşmaları göremez. Archive geçmişin tamamını tutar, her soruda yalnızca ilgili kısmını öne getirir.

Örnek kullanımlar:

- Kullanıcıyı haftalar sonra da hatırlayan asistan
- Grup sohbetinde "bunu kim, ne zaman söylemişti?" sorusuna cevap
- Uzun süren işlerde önceki kararları hatırlayan ajan
- İnterneti ve güçlü işlemcisi olmayan cihazlarda çalışan, küçük modelli hafıza

Archive cevabı kendisi yazmaz. Modele verilecek kanıt metnini hazırlar; cevabı kullandığınız model yazar.

## Hızlı başlangıç

Python 3.11 veya üstü gerekir.

```bash
python3 -m venv env
env/bin/pip install -e ".[dev,embed]"
env/bin/python ornek.py                       # model gerektirmez
env/bin/python -m archive.models download potion  # varsayılan model, yaklaşık 530 MB
```

```python
from archive.vb5 import Archive

mem = Archive.open("hafiza.sqlite3", window=8192)
mem.add_session("2023-05-08", [
    ("Ada", "I finally adopted a cat yesterday!"),
    ("Can", "That's great, what is the name?"),
    ("Ada", "Pamuk. She is white and very shy."),
])
print(mem.recall("What is the name of Ada's cat?"))
mem.close()
```

`recall` bir metin döndürür. Bu metni sorudan önce modelinize verin.

## Neler yapabilir?

| Özellik | Kısaca |
|---|---|
| Hatırlama | Sorunun kanıtını bulur, pencereye sığdırır |
| Açık sohbete ekleme | Oturum sürerken mesaj mesaj kaydeder |
| Güvenli kayıt | Program çökse de yarım oturum kalmaz |
| Aynı anda kullanım | Birden çok thread ve program aynı hafızayı kullanabilir |
| Silme ve düzeltme | Mesajı, oturumu veya kullanıcıyı kalıcı olarak siler |
| Kullanıcı ayırma | Bir dosyada birbirine karışmayan hafızalar |
| Aç/kapa ayarlar | Her özellik ayrı ayrı; hazır ayarlarla birlikte |
| Dosyalar | PDF, Word, TXT, MD, resimdeki yazı, ses kaydı, fotoğraf ve müzik; her biri ayrı açılır |
| "Bilmiyorum" uyarısı | Cevap hafızada olmayabilirse haber verir |
| Tarihe göre arama | "Geçen hafta ne konuştuk?" yalnız o haftaya bakar |
| Güncel bilgi işareti | Değişen adres, telefon gibi bilgilerin eskisini belirtir |
| Otomatik seçim (deneysel) | Cihaza ve soruya göre hazır ayar |

## İki hazır tarif

İkisi de EmbeddingGemma modelini ister (`python -m archive.models download gemma`).

| Tarif | Pencere | `Archive.open` içine verilecek |
|---|---|---|
| Dar pencere (small) | 4k–8k | `config={"preset": "gemma", "compact_pack": True}` |
| Geniş pencere (big) | 16k–32k | `config={"preset": "max_recall_16k"}` |

Pencere boyutunu `window` ile ayrıca verin ve dosyayı her açışta aynı ayarları yazın. `config="small"` adlı hazır ayar bu tarif değildir. Açık katmanlar: [Hazır ayarlar](docs/HAZIR-AYARLAR.md#small-ve-big-iki-hazır-tarif).


## Belgeler

| Belge | İçerik |
|---|---|
| [vB5'te neler düzeldi?](docs/DEGISIKLIKLER.md) | vB4.3'e göre düzeltilen hatalar |
| [Kurulum](docs/KURULUM.md) | Gereksinimler, modeller, çevrimdışı kullanım |
| [Kullanım](docs/KULLANIM.md) | Kaydetme, arama, dosyalar, modele bağlama, komut satırı |
| [Nasıl çalışır?](docs/NASIL-CALISIR.md) | Katmanlar ve bir sorunun izlediği yol |
| [Ayarlar](docs/AYARLAR.md) | Bütün anahtarlar |
| [Dosyalar](docs/DOSYALAR.md) | Belge, resim, ses ve müzik ekleme |
| [Otomatik seçim](docs/OTOMATIK-SECIM.md) | Soruya ve cihaza göre preset seçimi, yasaklama, kaynak sınırları |
| [Hazır ayarlar](docs/HAZIR-AYARLAR.md) | Hangi işte hangi preset |
| [Sorun giderme](docs/SORUN-GIDERME.md) | Hata mesajları ve sınırlar |
| [Geliştirici rehberi](docs/GELISTIRICI.md) | Klasörler, testler, yeni özellik ekleme |

## Köken ve lisans

**Yapımcı:** Yiğit Yanık (bnBurned)

Temel, [BL4z3es/Archive](https://github.com/BL4z3es/Archive/tree/2204a) projesidir. **Tüm hakları saklıdır.** Hak sahiplerinin yazılı izni olmadan kişisel kullanım dahil hiçbir amaçla kullanılamaz, kopyalanamaz veya dağıtılamaz. Ayrıntı: [LICENSE](LICENSE).
 Modellerin kendi lisansları [Kurulum](docs/KURULUM.md) sayfasındadır.
