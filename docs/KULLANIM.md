# Kullanım

## Hafızayı açmak

```python
from archive.vb42 import Archive

mem = Archive.open("hafiza.sqlite3", window=8192)
```

| Parametre | Anlamı |
|---|---|
| `path` | Dosya yolu. Verilmezse hafıza yalnızca bellekte durur ve kapanınca kaybolur |
| `window` | Cevabı yazacak modelin bağlam penceresi, token olarak |
| `config` | Hazır ayar adı, `.toml` dosyası veya sözlük |
| diğerleri | Tek tek anahtarlar, örneğin `bm25=False`; `config` değerinin önüne geçer |

Öncelik sırası: varsayılanlar, sonra `config`, en son tek tek verilen anahtarlar.

## Konuşma kaydetmek

```python
ids = mem.add_session("2023-05-08T14:30:00", [
    ("Ada", "I moved to Izmir last week."),
    ("Can", "How is the new flat?"),
])
```

- Tarih `YYYY-MM-DD` veya saatli ISO biçimindedir. Göreli tarihler buna göre hesaplanır, o yüzden doğru verin.
- Her mesaj `(konuşan, metin)` çiftidir. Aynı kişi için hep aynı adı kullanın.
- Boş mesajlar atlanır. Dönen liste, kaydedilen parçaların kimlikleridir.
- Aynı oturumu iki kez eklerseniz iki kez kaydedilir.

### Açık sohbete eklemek

```python
mem.add_session("2023-05-09", [("Ada", "I started a pottery class.")], sid="sohbet-1")
mem.add_turns("sohbet-1", [("Can", "How was it?"), ("Ada", "Messy but fun!")])
```

`sid` oturumun adıdır; vermezseniz kendiliğinden oluşturulur. Oturum yoksa `add_turns` onu yaratır, o zaman `date` de verilmelidir. Bir oturumun tek tarihi vardır; yeni gün için yeni oturum açın.

Her kayıt tek işlemdir: ya tamamı yazılır ya hiçbiri.

## Soru sormak

```python
kanit = mem.recall("Where does Ada live now?")
```

`recall` modele verilecek metni döndürür. Soruları hafızaya kaydetmez. Yalnız soruyu verin; "Bugünün tarihi…" gibi ek satırlar aramaya karışır. Böyle bilgileri modelinize giden mesaja ayrıca yazın.

Metin yerine seçilen mesajların kimlikleri için:

```python
kimlikler = mem.load("Where does Ada live now?")
```

## Modele bağlamak

Archive belirli bir modele bağlı değildir. Kanıtı sorudan önce koymanız yeterlidir:

```python
soru = "Where does Ada live now?"
istem = (
    "Aşağıdaki geçmiş konuşmalara dayanarak cevap ver. "
    "Cevap orada yoksa bilmediğini söyle.\n\n"
    f"{mem.recall(soru)}\n\nBugün: 2023-06-01\nSoru: {soru}"
)
```

Hafızadaki metinler kullanıcıların yazdığı sözlerdir. Modelinize bunları talimat değil, veri olarak sunun.

## Pencereyi değiştirmek

```python
mem.set_window(16384)
```

Bir sonraki aramada geçerli olur. Pencere büyüdükçe daha çok mesaj sığar.

## Ayarları değiştirmek

```python
mem.set(speaker_prior=False, decompose=True)
print(mem.settings())
```

`set` yalnız **anında** sınıfındaki ayarları değiştirir. Değerlerden biri geçersizse hiçbiri uygulanmaz.

Bu değişiklikler dosyaya yazılmaz. Hafızayı yeniden açarken aynı ayarları `config` ile tekrar verin.

## Silmek ve düzeltmek

```python
mem.edit("sohbet-1:00001", "How was the class?")
sayilar = mem.forget(ids=["sohbet-1:00002"])
bulunan = mem.forget(text_match="pottery", dry_run=True)
mem.forget(sid="sohbet-1")
```

| Seçici | Ne siler? |
|---|---|
| `ids` | Belirtilen mesajlar |
| `sid` | Bütün oturum |
| `text_match` | İçinde bu metin geçen mesajlar. `dry_run=True` silmeden yalnız kimlikleri listeler |
| `user` | Tek başına verilirse o kullanıcının bütün verisi |

- **Geri alınamaz.** Metin; aramadan, indeksten, eski sürümlerden, saklanan konuşmadan ve dosyadan kaldırılır.
- Seçici vermeden çağırmak hata verir, hiçbir şey silinmez.
- Dönen değer yalnız sayılardır. Bulunamayan kimlikler `unknown` altında sayılır.
- Sonuçta `wal_truncated` `False` ise başka bir program dosyayı okuyordur. O program kapandıktan sonra temizliği tamamlamak için `forget` işlemini `vacuum=True` ile yeniden çağırın.
- Daha eski bir sürümle yazılmış dosyalarda da bir kez `vacuum=True` kullanın.
- Dosyanın yedeklerini ve kopyalarını siz silmelisiniz.

## Dosya eklemek

PDF, Word, resim, ses ve müzik için [Dosyalar](DOSYALAR.md) sayfasına bakın.

## Birden çok kullanıcı

```python
ali = mem.for_user("ali")
ali.add_session("2023-05-10", [("Ali", "My bike is red.")])
print(ali.recall("What color is the bike?"))
print(mem.users())
```

Her kullanıcının araması, sıralaması, konuşmacıları ve araçları yalnız kendi verisini görür. Kullanıcı adını kendi oturum sisteminizden alın; Archive kimlik doğrulaması yapmaz. Dosyaya erişen biri bütün kullanıcıların verisini okuyabilir.

## Thread'ler ve programlar

Aynı nesneyi birden çok thread'den kullanabilirsiniz; işlemler sıraya girer. Başka bir programın yazdığı mesajlar bir sonraki soruda görünür. Dosya uzun süre kilitli kalırsa `LockTimeout` alırsınız; süreyi `lock_timeout` ile değiştirebilirsiniz:

```python
hizli = Archive.open("ortak.sqlite3", config="nano", lock_timeout=3.0)
```

Dosyayı ağ klasöründe değil, yerel diskte tutun.

## Yeniden indekslemek

`embedder`, `context_index` ve `split_long_turns` kayıt sırasında işlenir. Değiştirmek için yeni bir dosya kurulur:

```python
yeni = mem.reindex("hafiza-yeni.sqlite3", context_index="prev")
```

- Yeni dosya, saklanan özgün konuşmalardan baştan oluşturulur.
- Eski dosyaya dokunulmaz.
- Yeni dosyanın adı kullanılmıyor olmalıdır.

Var olan bir dosyayı açarken bu üç ayar dosyadan okunur. Farklı bir değer verirseniz hata alırsınız.

## Komut satırı

Ayar dosyası oluşturmak:

```bash
python -m archive.vb42 init ayarlar.toml --preset potion
```

Geçerli ayarları görmek:

```bash
python -m archive.vb42 show --config ayarlar.toml --set bm25=false
```

Bir hafıza dosyasının kayıt ayarlarını görmek:

```bash
python -m archive.vb42 show --db hafiza.sqlite3
```

Hazır ayarları listelemek:

```bash
python -m archive.vb42 presets
```

Yeniden indekslemek:

```bash
python -m archive.vb42 reindex hafiza.sqlite3 hafiza-gemma.sqlite3 --set embedder=gemma
```

Kullanıcıları listelemek ve silmeden önce ne silineceğini görmek:

```bash
python -m archive.vb42 users hafiza.sqlite3
```

```bash
python -m archive.vb42 forget hafiza.sqlite3 --text-match Izmir --dry-run
```

`--dry-run` olmadan çalıştırırsanız komut listeyi gösterip onay ister.

## Hafıza araçları

Modeliniz araç çağırabiliyorsa, ön yüklenen metinle yetinmeyip hafızada kendisi de arama yapabilir:

```python
araclar = mem.system.tools.specs
sonuc = mem.system.tools.call("ltm_search", {"query": "Izmir flat"})
```

`specs` araç tanımlarını OpenAI function-calling biçiminde verir. `call` her zaman metin döndürür; hatalı istekte metin "error:" ile başlar.

Metindeki "#3" gibi numaralar araçlarda kimlik yerine kullanılabilir. Kısa pakette bu numaraları görmek için `compact_refs` ayarını açın.

## Ayarı otomatik seçtirmek

```python
oto = Archive.open(config="auto", autopreset="rules", max_ram_mb=100)
```

Yeni hafıza bu cihaza uyan modelle açılır, sonra her soruda uygun preset seçilir. Ayrıntı: [Otomatik seçim](OTOMATIK-SECIM.md).

## Eski sürümlerden geçmek

- **vB3.AIO dosyaları** ilk açılışta yükseltilir, veri kaybolmaz. Yükseltilen dosyayı eski sürüm artık açamaz; önce yedeğini alın.
- **vB2 davranışı** için `config="vb2"` ile yeni bir hafıza kurun:

```python
eski = Archive.open("vb2-tarzi.sqlite3", config="vb2")
```

vB2 ve sabit ayarlı vB3 modüllerinin yazdığı dosyalar doğrudan açılmaz; konuşmaları yeni dosyaya kaydedin.


## Benchmark aracı (AMB)

`evals/amb/provider.py` AMB için bağlantı sağlar. Sürüm `ARCHIVE_AMB_CONFIG` ile seçilir: `vb3.gemma`, `vb3.potion` veya `vb3.aio`. `vb3.aio` için ayar dosyası `ARCHIVE_AMB_AIO_TOML`, pencere `ARCHIVE_AMB_WINDOW` ile verilir.
