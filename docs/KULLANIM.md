# Kullanım

## Hafızayı açmak

```python
from archive.vb3_aio import AIOMemory

mem = AIOMemory.open("hafiza.sqlite3", window=8192)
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
python -m archive.vb3_aio init ayarlar.toml --preset potion
```

Geçerli ayarları görmek:

```bash
python -m archive.vb3_aio show --config ayarlar.toml --set bm25=false
```

Bir hafıza dosyasının kayıt ayarlarını görmek:

```bash
python -m archive.vb3_aio show --db hafiza.sqlite3
```

Hazır ayarları listelemek:

```bash
python -m archive.vb3_aio presets
```

Yeniden indekslemek:

```bash
python -m archive.vb3_aio reindex hafiza.sqlite3 hafiza-gemma.sqlite3 --set embedder=gemma
```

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
oto = AIOMemory.open(config="auto", autopreset="rules", max_ram_mb=100)
```

Yeni hafıza bu cihaza uyan modelle açılır, sonra her soruda uygun preset seçilir. Ayrıntı: [Otomatik seçim](OTOMATIK-SECIM.md).

## Sabit ayarlı sürümler

```python
from archive.vb3_potion import VB3PotionMemory
from archive.vb3_gemma import VB3GemmaMemory
```

İkisinde de `open`, `add_session`, `load`, `recall` ve `close` vardır. `set`, `settings` ve `reindex` yalnız `AIOMemory` içindedir. `AIOMemory`, bu sürümlerin yazdığı dosyaları açmaz.

## Benchmark aracı (AMB)

`evals/amb/provider.py` AMB için bağlantı sağlar. Sürüm `ARCHIVE_AMB_CONFIG` ile seçilir: `vb3.gemma`, `vb3.potion` veya `vb3.aio`. `vb3.aio` için ayar dosyası `ARCHIVE_AMB_AIO_TOML`, pencere `ARCHIVE_AMB_WINDOW` ile verilir.
