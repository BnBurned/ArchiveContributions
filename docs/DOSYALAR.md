# Dosyalar

Archive, sohbetin yanında dosyaları da hatırlayabilir. Dosyayı sohbet modeli açmaz: Archive içindekini kayıt sırasında kendi bilgisayarınızda yazıya çevirir, soru gelince modele yalnız bulunan yazıyı verir.

| Tür | Ayar | Ne kaydedilir? |
|---|---|---|
| PDF, Word (DOCX), TXT, MD | `files_text` | Yazının tamamı, sayfa sayfa |
| Resim, taranmış PDF | `files_ocr` | İçindeki yazı |
| Ses kaydı, video | `files_audio` | Konuşmanın yazısı, zaman aralığıyla |
| Yazısız fotoğraf | `files_photo` | Aramak için resmin anlamı |
| Müzik | `files_music` | Ad, sanatçı, albüm, süre |

Hepsinde dosyanın adı, tarihi, notu ve yanındaki mesajlar da saklanır. Özelliklerin hepsi başta kapalıdır. `documents` yalnız yazılı belgeleri, `multimodal` hepsini açar. İstediğinizi tek tek de seçebilirsiniz:

```toml
files = true
files_text = true
files_ocr = true
files_audio = false
files_photo = false
files_music = true
```

## Dosya eklemek

```python
from archive.vb5 import Archive

mem = Archive.open("belgeli.sqlite3", config="documents")
mem.add_session("2026-09-14", [("Ada", "Here is my biology homework.")], sid="s1")
dosya = mem.add_file("odev.txt", sid="s1", note="biyoloji ödevi")
print(mem.file_status(dosya)["status"])
print(mem.recall("3 ay önceki ödevde ne soruluyordu?", now="2026-12-19"))
```

- `sid` dosyayı o oturuma bağlar. Oturuma bağlı değilse `date` verin.
- `note` isteğe bağlıdır ama aramayı kolaylaştırır; özellikle fotoğraflarda kısa bir not yazın.
- Büyük dosyalarda `background=True` verirseniz işlem arka planda sürer. `mem.wait_files()` bitmesini bekler.
- Ses ile müzik karışırsa türü kendiniz belirtin: `kind="audio"` veya `kind="music"`.

Cevapta kaynağı görünür: `[dosya odev.pdf, sayfa 2 @ 2026-09-14]`.

## Durumlar

| `status` | Anlamı |
|---|---|
| `ready` | Dosya işlendi |
| `pending` | İşlenmeyi bekliyor; `mem.process_pending()` devam ettirir |
| `partial` | Bir kısmı işlendi |
| `reference` | İçi okunmadı; yalnız ad, tarih, not ve yanındaki mesajlarla bulunur |

Nedeni `mem.file_status(dosya)["processors"]` içinde yazar. Bir türü sonradan açarsanız `mem.process_pending()` eski dosyaları da işler; bunun için dosyanın aslı duruyor olmalıdır.

## Tarihle aramak

Soruda hem dosyadan ("ödev", "PDF", "photo", "kayıt" gibi) hem tarihten ("3 ay önce", "last week", "eylülde") söz edilirse o tarihteki dosyalar öne alınır. Tarih bugüne göre hesaplanır; başka bir gün için `now` verin.

## Listelemek ve silmek

```python
for d in mem.files():
    print(d["name"], d["date"], d["status"])
asil = mem.file_path(dosya)
print(mem.forget(file=dosya, dry_run=True))   # yalnız sayar, silmez
mem.forget(file=dosya)
```

Silme; çıkarılan yazıyı, indeksi ve Archive'ın sakladığı kopyayı kaldırır. Sizin eklediğiniz ilk dosyaya dokunmaz. Oturumu veya kullanıcıyı silince dosyaları da silinir.

`file` ile birlikte `user` verirseniz yalnız o kullanıcının belirttiğiniz dosyası silinir, diğer verisi kalır.

Hafızayı taşırken veya yedeklerken `<dosya>.files` klasörünü de kopyalayın.

## Komut satırı

```bash
python -m archive.vb5 add-file belgeli2.sqlite3 odev.txt --date 2026-09-14 --config documents
```

```bash
python -m archive.vb5 files belgeli2.sqlite3
```

## Sınırlar

- **Fotoğraf** aranırken soru İngilizce olmalıdır. Uygun resim yokken yanlış resim gelebilir veya var olan bulunamayabilir; isabeti ölçülmedi.
- **Ses** yazıları hatalı olabilir, Türkçede daha çok. Önemli sözleri aslından denetleyin.
- **OCR** el yazısı için değildir. Çok sütunlu sayfalarda satırlar karışabilir, `ı` ile `i` karışabilir. Yan çevrilmiş yazı okunmaz.
- **Şifreli PDF** okunmaz.
- Uzun bir belge sohbetin yerini almasın diye dosyalara bütçenin yalnız bir kısmı ayrılır; tek soruda bütün belge gelmez.
- Dosyaların içindeki yazı veridir. Modelinize bunları talimat olarak sunmayın.
- Dosya eklenen bir hafıza artık vB4.1 ile açılmaz.
