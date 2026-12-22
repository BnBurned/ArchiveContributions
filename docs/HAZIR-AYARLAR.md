# Hazır ayarlar

Hazır ayar (preset), belirli bir iş için birlikte seçilmiş anahtarlardır.

```python
mem = Archive.open("hafiza.sqlite3", config="fast")
```

| Ad | Ne için | İndeks |
|---|---|---|
| `nano` | Model dosyası istemez. En kısıtlı cihaz; yalnız kelime benzerliği. | hashing |
| `micro` | Çok az RAM. İngilizce. | potion-2m |
| `small` | Az RAM ile dengeli seçim. İngilizce. | potion-8m |
| `medium` | Daha güçlü küçük cihaz. İngilizce. | potion-32m |
| `potion` | Varsayılan. Hızlı, genel kullanım. | potion |
| `gemma` | vB3.gemma ayarları. Anlam yakınlığının önemli olduğu işler. | gemma |
| `locomo` | potion + bağlamlı indeksleme + öğrenilmiş sıralayıcı. Günlük sohbet verisi. | potion, context_index = prev |
| `compact` | Varsayılan + kısa paket. | potion |
| `precise` | Kısa paket + hafif reranker. Reranker modeli gerekir. | potion |
| `max_recall` | 4k–8k pencerede en çok kanıtı getirmek. gemma ile aynı. | gemma |
| `max_recall_16k` | 16k pencere. gemma; BM25 ve konuşmacı önceliği kapalı. | gemma |
| `longmemeval` | Asistanla yapılmış uzun sohbet geçmişi. Varsayılan ile aynı. | potion |
| `fast` | En düşük süre. Hesaplanmış tarihleri yazmaz. | potion |
| `group_chat` | İsimli kişilerin sohbeti. gemma ile aynı. | gemma |
| `assistant_chat` | Kullanıcı–asistan sohbeti. Konuşmacı önceliği kapalı. | potion |
| `temporal` | Zaman soruları. Tarih çözme ve zaman sırası açık, BM25 ve konuşmacı önceliği kapalı. | gemma |
| `multi_evidence` | Cevabı birden çok mesaja dağılmış sorular. gemma ile aynı. | gemma |
| `vb2` | Eski vB2 sürümünün davranışı. Ayarlarının çoğu sabittir. | potion, base = vB2 |
| `documents` | Varsayılan + PDF, Word, TXT ve MD dosyaları. | potion |
| `multimodal` | Varsayılan + bütün dosya türleri. OCR, ses ve fotoğraf modelleri gerekir. | potion |
| `inference` | Bulunanlardan sonuç çıkarmayı gerektiren sorular. gemma ile aynı. | gemma |

Bazı adlar aynı ayara çıkar. Amaç, işin adını yazarak seçim yapabilmenizdir.

## Small ve big: iki hazır tarif

Pencere boyutuna göre iki hazır yapılandırma. İkisi de EmbeddingGemma modelini ister:

```bash
python -m archive.models download gemma
```

```python
# Dar pencere (small): 4k–8k
dar = Archive.open("tarif.sqlite3", window=4096, config={"preset": "gemma", "compact_pack": True})
dar.close()

# Geniş pencere (big): 16k–32k
genis = Archive.open("tarif.sqlite3", window=16384, config={"preset": "max_recall_16k"})
genis.close()
```

| Katman | Dar pencere (small) | Geniş pencere (big) |
|---|---|---|
| Amaç | Az yere çok mesaj sığdırmak | Büyük pencerede anlam aramasına dayanan sade seçim |
| Embedding modeli | gemma | gemma |
| BM25 kelime puanı | Açık | Kapalı (basit tf-idf puanı kullanılır) |
| Konuşmacı önceliği | Açık | Kapalı |
| Kısa paket | Açık | Kapalı |
| Graf, hesaplı paketleme, uzun mesajı bölme | Açık | Açık |
| Göreli tarih çözme, zaman sırası | Açık | Açık |
| Reranker, öğrenilmiş sıralayıcı, `no_match`, `date_search`, `updates` | Kapalı | Kapalı |

- **Ayarları her açışta verin.** Dosyada yalnız kayıt ayarları (model, bölme, indeks) saklanır. `config` vermeden açarsanız hata almazsınız, ama kısa paket kapanır, `bm25` ve konuşmacı önceliği yeniden açılır.
- `window` dosyada saklanmaz ve `config` ile belirlenmez; verilmezse 8192 olur.
- İki tarifin kayıt ayarları aynıdır; aynı dosya `reindex` olmadan ikisiyle de açılabilir.
- `config="small"` bu tarif değildir; o ad, az RAM isteyen ve İngilizce için olan ayrı bir hazır ayardır.

## Nasıl seçilir?

1. **Cihaz:** RAM azsa ve veri İngilizceyse `small`; o da sığmıyorsa `micro`; model dosyası hiç konamıyorsa `nano`. RAM sorun değil ama süre önemliyse `fast`.
2. **Veri:** İsimli kişilerin sohbeti için `group_chat`, kullanıcı–asistan geçmişi için `assistant_chat`.
3. **Soru türü:** Sorular hep aynı türdense `temporal`, `multi_evidence` veya `inference`.
4. Emin değilseniz `potion` ile başlayın.

Seçimi programa bırakmak için: [Otomatik seçim](OTOMATIK-SECIM.md).

Preset bir başlangıç önerisidir. Kendi verinizde birkaç soruyla deneyip karşılaştırın.

## Küçük cihazlar

`nano`, `micro`, `small` ve `medium` göreli tarihleri hesaplamaz ve reranker kullanmaz; bu sayede hızlıdır. Mesajın kendi tarihi yine görünür.

```bash
python -m archive.models download --preset small
```

```python
kucuk = Archive.open("cihaz.sqlite3", config="nano", window=4096)
```

- `nano` "cat" ile "pet" arasındaki yakınlığı görmez; soruda mesajdaki kelimeler geçmelidir.
- `micro`, `small` ve `medium` İngilizce içindir. Başka diller için `potion` veya `gemma` gerekir.
- RAM ve süreyi hedef cihazda ölçün; başka bir bilgisayardaki değer geçerli olmaz.

## Geçiş

Son sütun hafızanın nasıl kaydedildiğini gösterir. İki presetin indeksi aynıysa geçmek için hafızayı yeni presetle tekrar açmak yeter. Farklıysa `reindex` gerekir:

```bash
python -m archive.vb5 reindex eski.sqlite3 yeni.sqlite3 --config gemma
```

## Preseti değiştirerek kullanmak

```python
mem = Archive.open("hafiza.sqlite3", config="fast", window=4096, prf=True)
```

Aynısı ayar dosyasında:

```toml
preset = "fast"
prf = true
```
