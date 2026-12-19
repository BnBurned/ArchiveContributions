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
python -m archive.vb43 reindex eski.sqlite3 yeni.sqlite3 --config gemma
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
