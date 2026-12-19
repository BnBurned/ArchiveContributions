# Archive vB3.AIO.autopreset

> **Bu sürüm ne?**
>
> | | |
> |---|---|
> | **Model** | vB3.AIO.2 ile aynı modeller; açıldığında cihaza uygun olanı kendisi seçer |
> | **Ne için** | Ayarla uğraşmak istemeyenler ve RAM'i sınırlı cihazlar |
> | **Farkı** | vB3.AIO.2'nin aynısı, ama **hazır ayarı (preset) soruya ve cihazın kaynaklarına göre otomatik seçer**. Presetler yasaklanabilir, RAM ve süre sınırı konabilir. Otomatik seçim varsayılanda kapalıdır; `cascade` modu deneyseldir |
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
env/bin/python ornek_vb3.py                       # model gerektirmez
env/bin/python -m archive.models download potion  # varsayılan model, yaklaşık 530 MB
```

```python
from archive.vb3_aio import AIOMemory

mem = AIOMemory.open("hafiza.sqlite3", window=8192)
mem.add_session("2023-05-08", [
    ("Ada", "I finally adopted a cat yesterday!"),
    ("Can", "That's great, what is the name?"),
    ("Ada", "Pamuk. She is white and very shy."),
])
print(mem.recall("What is the name of Ada's cat?"))
mem.close()
```

`recall` bir metin döndürür. Bu metni sorudan önce modelinize verin.

## Hangi sürüm?

| Sürüm | Modül | Ne zaman |
|---|---|---|
| vB3.potion | `archive/vb3_potion.py` | Sabit ayar, düşük süre |
| vB3.gemma | `archive/vb3_gemma.py` | Sabit ayar, cümle anlamına daha duyarlı model |
| vB3.AIO.autopreset | `archive/vb3_aio.py` | Her özelliği açıp kapatmak, hazır ayar kullanmak |

Emin değilseniz `AIOMemory` ile başlayın: varsayılanı vB3.potion ile aynıdır.

## Belgeler

| Belge | İçerik |
|---|---|
| [Kurulum](docs/KURULUM.md) | Gereksinimler, modeller, çevrimdışı kullanım |
| [Kullanım](docs/KULLANIM.md) | Kaydetme, arama, dosyalar, modele bağlama, komut satırı |
| [Nasıl çalışır?](docs/NASIL-CALISIR.md) | Katmanlar ve bir sorunun izlediği yol |
| [Ayarlar](docs/AYARLAR.md) | Bütün anahtarlar |
| [Otomatik seçim](docs/OTOMATIK-SECIM.md) | Soruya ve cihaza göre preset seçimi, yasaklama, kaynak sınırları |
| [Hazır ayarlar](docs/HAZIR-AYARLAR.md) | Hangi işte hangi preset |
| [Sorun giderme](docs/SORUN-GIDERME.md) | Hata mesajları ve sınırlar |
| [Geliştirici rehberi](docs/GELISTIRICI.md) | Klasörler, testler, yeni özellik ekleme |

## Köken ve lisans

**Tüm hakları saklıdır.** Hak sahiplerinin yazılı izni olmadan kişisel kullanım dahil hiçbir amaçla kullanılamaz, kopyalanamaz veya dağıtılamaz. Ayrıntı: [LICENSE](LICENSE).

Temel, [BL4z3es/Archive](https://github.com/BL4z3es/Archive/tree/2204a) projesidir. Modellerin kendi lisansları [Kurulum](docs/KURULUM.md) sayfasındadır.
