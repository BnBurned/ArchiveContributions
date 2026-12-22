# Ayarlar

Ayarlar üç yoldan verilebilir:

```python
mem = Archive.open("hafiza.sqlite3", config="ayarlar.toml")          # dosya
mem = Archive.open("hafiza.sqlite3", config={"preset": "potion", "decompose": True})
mem = Archive.open("hafiza.sqlite3", bm25=False)                      # tek tek
```

Açıklamalı bir ayar dosyası için: `python -m archive.vb5 init ayarlar.toml`. Dosyadan istediğiniz satırları silebilirsiniz; eksikler varsayılanı alır.

**İki sınıf vardır:**

- **Anında:** Kayıtlı hafızada hemen değişir (`mem.set`).
- **Yeniden indeksleme:** Kayıt sırasında işlenir; değiştirmek için `mem.reindex` ile yeni dosya kurulur.

**Birlikte kullanılamayanlar:**

| Bileşim | Neden |
|---|---|
| `learned_ranker` + `reranker` | İkisi aynı aday listesini sıralar |
| `mmr` + `cost_packing` | Paketleme, mmr'nin sırasını siler |
| `stale = "order"` + `time_order` | Zaman sırası, stale'in sırasını siler |
| `compact_pack` + `stale` | Kısa pakette not için satır yoktur |
| `compact_pack` + `time_order = false` | Kısa paket her zaman zaman sırasındadır |
| `neighbour_turns` veya `compact_refs`, `compact_pack` olmadan | Bunlar kısa paketin parçasıdır |
| `updates` + `stale` veya `base = "vB2"` | İkisi de eski mesajları işaretler; vB2 kendi gösterimini korur |
| `no_match` + `potion-32m` | Bu model için eşik yoktur |
| `second_embedder` ile aynı `embedder` | İkinci indeks farklı bir model olmalıdır |
| `learned_ranker` + küçük potion modelleri | Bu modeller için eğitilmiş sıralayıcı yoktur |

Uyumsuz bir bileşim, yanlış bir ad veya geçersiz bir değer açık bir hata verir.

## Kayıt

### `embedder`

Mesajları ve soruyu sayı dizisine (embedding) çeviren model. potion: hızlı, çok dilli, kelime tabanlı küçük model. gemma: EmbeddingGemma; cümlenin bütününe bakar, daha yavaştır. hashing: model dosyası istemez, yalnız kelime benzerliğini görür. potion-2m / 8m / 32m: küçük cihazlar için, yalnız İngilizce küçük modeller.

- **Ne zaman:** Hız için potion, anlam yakınlığı önemliyse gemma, RAM çok azsa küçük potion modelleri, hiç model dosyası istemiyorsanız hashing.
- **Geçerli değerler:** "potion", "gemma", "hashing", "potion-2m", "potion-8m", "potion-32m"
- **Varsayılan:** `"potion"`
- **Sınıf:** yeniden indeksleme

### `context_index`

prev: her mesajın arama metnine bir önceki mesajın ilk 25 kelimesi eklenir. Modele gösterilen metin değişmez.

- **Ne zaman:** "Evet, aynen" gibi tek başına anlamsız kısa cevapların çok olduğu sohbetlerde denenebilir.
- **Geçerli değerler:** "off", "prev"
- **Varsayılan:** `"off"`
- **Sınıf:** yeniden indeksleme

### `split_long_turns`

1500 karakterden uzun mesajı art arda parçalara böler (#p2, #p3...). Kapalıyken 1500. karakterden sonrası arama ve gösterim için atılır.

- **Ne zaman:** Uzun asistan cevapları varsa açık kalsın.
- **Geçerli değerler:** true, false
- **Varsayılan:** `true`
- **Sınıf:** yeniden indeksleme

## Kelime araması

### `bm25`

Soruyla ortak kelimeleri BM25 ile puanlar: nadir kelime daha değerlidir, tekrarın etkisi giderek azalır, uzun mesaj dengelenir. Kapalıyken eski tf-idf puanı kullanılır. Puanlamada yalnız o kullanıcının mesajları sayılır; bu, bm25 kapalıyken de böyledir.

- **Ne zaman:** İsim, yer, ürün gibi birebir geçen kelimeler önemliyse açık kalsın.
- **Geçerli değerler:** true, false
- **Varsayılan:** `true`
- **Sınıf:** anında

### `bm25_k1`

Aynı kelimenin tekrarının ne kadar sayılacağı. Büyüdükçe tekrar daha çok puan getirir.

- **Ne zaman:** Genelde değiştirmeye gerek yoktur. bm25 açıkken etkilidir.
- **Geçerli değerler:** 0.0 – 10.0
- **Varsayılan:** `1.2`
- **Sınıf:** anında

### `bm25_b`

Uzunluk dengelemesi. 0: uzunluk önemsiz, 1: tam dengeleme.

- **Ne zaman:** Genelde değiştirmeye gerek yoktur. bm25 açıkken etkilidir.
- **Geçerli değerler:** 0.0 – 1.0
- **Varsayılan:** `0.75`
- **Sınıf:** anında

## Sıralama

### `speaker_prior`

Soruda tam olarak bir konuşmacının adı geçiyorsa onun mesajlarına puan ekler, diğerlerinden düşer. Hiç ad yoksa veya birden çok ad varsa bir şey yapmaz.

- **Ne zaman:** İsimli kişilerin sohbetlerinde. Roller yalnız user/assistant ise devreye girmez.
- **Geçerli değerler:** true, false
- **Varsayılan:** `true`
- **Sınıf:** anında

### `speaker_bonus`

Adı geçen konuşmacının mesajlarına eklenen puan.

- **Ne zaman:** speaker_prior açıkken etkilidir.
- **Geçerli değerler:** 0.0 – 5.0
- **Varsayılan:** `0.2`
- **Sınıf:** anında

### `speaker_penalty`

Diğer konuşmacıların mesajlarından düşülen puan.

- **Ne zaman:** speaker_prior açıkken etkilidir.
- **Geçerli değerler:** 0.0 – 5.0
- **Varsayılan:** `0.1`
- **Sınıf:** anında

### `learned_ranker`

İlk adayları benzerlik, kelime puanı, graf ve uzunluk gibi özelliklere bakan küçük bir lojistik modelle yeniden sıralar. Doğru model embedder ve context_index'e göre kendiliğinden seçilir.

- **Ne zaman:** İsimli ve kısa mesajlı sohbetlerde denenebilir. reranker ile birlikte açılamaz.
- **Geçerli değerler:** true, false
- **Varsayılan:** `false`
- **Sınıf:** anında

## Reranker

### `reranker`

İlk adayları soruyla birlikte okuyan ayrı bir modelle (cross-encoder) yeniden sıralar. tiny: çok küçük TinyBERT. light: küçük MiniLM, az aday. heavy: bge-reranker-base, daha büyük ve belirgin şekilde yavaş. true: reranker_model ile verilen kendi modeliniz.

- **Ne zaman:** Süre önemli değilse ve pencere darsa. Bütün adaylar zaten sığıyorsa sırayı değiştirmek seçimi değiştirmez.
- **Geçerli değerler:** "off", "tiny", "light", "heavy" (veya true / false)
- **Varsayılan:** `"off"`
- **Sınıf:** anında

### `reranker_model`

Kendi cross-encoder modelinizin klasörü: tek bir .onnx dosyası ve tokenizer.json içermelidir.

- **Ne zaman:** reranker = true iken kullanılır.
- **Geçerli değerler:** klasör veya .onnx yolu
- **Varsayılan:** `""`
- **Sınıf:** anında

### `reranker_pool`

Kendi modelinize verilecek aday sayısı. Arttıkça süre uzar.

- **Ne zaman:** reranker = true iken kullanılır.
- **Geçerli değerler:** 2 – 500
- **Varsayılan:** `100`
- **Sınıf:** anında

### `reranker_mode`

rrf: eski sıra ile modelin sırasını birleştirir. pure: yalnız modelin sırasını kullanır.

- **Ne zaman:** reranker = true iken kullanılır.
- **Geçerli değerler:** "rrf", "pure"
- **Varsayılan:** `"rrf"`
- **Sınıf:** anında

### `reranker_tiny_model`

tiny için model klasörü. Boşsa ARCHIVE_RERANKER_TINY_DIR değişkenine, sonra model klasörüne bakılır.

- **Ne zaman:** reranker = "tiny" iken kullanılır.
- **Geçerli değerler:** klasör yolu
- **Varsayılan:** `""`
- **Sınıf:** anında

### `reranker_tiny_pool`

tiny için aday sayısı.

- **Ne zaman:** reranker = "tiny" iken kullanılır.
- **Geçerli değerler:** 2 – 500
- **Varsayılan:** `30`
- **Sınıf:** anında

### `reranker_tiny_mode`

tiny için birleştirme biçimi.

- **Ne zaman:** reranker = "tiny" iken kullanılır.
- **Geçerli değerler:** "rrf", "pure"
- **Varsayılan:** `"rrf"`
- **Sınıf:** anında

### `reranker_light_model`

light için model klasörü. Boşsa ARCHIVE_RERANKER_LIGHT_DIR değişkenine, sonra model klasörüne bakılır.

- **Ne zaman:** reranker = "light" iken kullanılır.
- **Geçerli değerler:** klasör yolu
- **Varsayılan:** `""`
- **Sınıf:** anında

### `reranker_light_pool`

light için aday sayısı.

- **Ne zaman:** reranker = "light" iken kullanılır.
- **Geçerli değerler:** 2 – 500
- **Varsayılan:** `30`
- **Sınıf:** anında

### `reranker_light_mode`

light için birleştirme biçimi.

- **Ne zaman:** reranker = "light" iken kullanılır.
- **Geçerli değerler:** "rrf", "pure"
- **Varsayılan:** `"rrf"`
- **Sınıf:** anında

### `reranker_heavy_model`

heavy için model klasörü. Boşsa ARCHIVE_RERANKER_HEAVY_DIR değişkenine, sonra model klasörüne bakılır.

- **Ne zaman:** reranker = "heavy" iken kullanılır.
- **Geçerli değerler:** klasör yolu
- **Varsayılan:** `""`
- **Sınıf:** anında

### `reranker_heavy_pool`

heavy için aday sayısı.

- **Ne zaman:** reranker = "heavy" iken kullanılır.
- **Geçerli değerler:** 2 – 500
- **Varsayılan:** `40`
- **Sınıf:** anında

### `reranker_heavy_mode`

heavy için birleştirme biçimi.

- **Ne zaman:** reranker = "heavy" iken kullanılır.
- **Geçerli değerler:** "rrf", "pure"
- **Varsayılan:** `"rrf"`
- **Sınıf:** anında

## Paketleme ve gösterim

### `cost_packing`

Mesajları token başına değerine göre seçer: uzun bir mesaj yer alabilmek için daha yüksek puan almalıdır. Kapalıyken yalnız puana bakılır.

- **Ne zaman:** Mesaj uzunlukları çok farklıysa açık kalsın.
- **Geçerli değerler:** true, false
- **Varsayılan:** `true`
- **Sınıf:** anında

### `resolve_dates`

"yesterday" gibi sözlerin yanına hesaplanan tarihi yazar: yesterday [2023-05-07]. Mesajın kendi tarihi her durumda görünür. Tarih tahmin edilmez: "2-3 weeks ago", "a few weeks ago", "birkaç gün önce" gibi sözlere ve yılı söylenmeyen günlere ("May 3") tarih yazılmaz.

- **Ne zaman:** Zaman soruları önemliyse açık, en düşük süre gerekiyorsa kapalı.
- **Geçerli değerler:** true, false
- **Varsayılan:** `true`
- **Sınıf:** anında

### `time_order`

Seçilen mesajları zaman sırasıyla gösterir; tarihsizler başta gelir. Kapalıyken puan sırasıyla gösterir. Hangi mesajların seçildiğini değiştirmez.

- **Ne zaman:** Olayların sırası önemliyse açık kalsın.
- **Geçerli değerler:** true, false
- **Varsayılan:** `true`
- **Sınıf:** anında

### `stale`

Birbirine çok benzeyen tarihli iki mesajdan eskisini belirtir. order: eskisini yenisinin arkasına koyar (time_order kapalı olmalı). mark: eski mesaja "older; newer version" notu ekler. Hiçbir mesaj silinmez.

- **Ne zaman:** Değişen bilgilerde (adres, sayı, plan) denenebilir.
- **Geçerli değerler:** "off", "order", "mark"
- **Varsayılan:** `"off"`
- **Sınıf:** anında

## Kısa paket

### `compact_pack`

Mesajları oturuma göre gruplar, tarihi oturum başında bir kez yazar, her mesajı tek satırda "Konuşmacı: metin" olarak verir. Tekrarlanan etiket ve bağlantı satırları kalkar, boşalan yere daha çok mesaj girer.

- **Ne zaman:** Dar pencerede veya çok sayıda kısa mesaj varsa. stale açıkken veya time_order kapalıyken kullanılamaz.
- **Geçerli değerler:** true, false
- **Varsayılan:** `false`
- **Sınıf:** anında

### `compact_refs`

Kısa pakette her satırın başına "#3" gibi bir numara yazar. Numaralar kapalıyken de geçerlidir, yalnız görünmez.

- **Ne zaman:** Modeliniz hafıza araçlarını kullanıyorsa. compact_pack ister.
- **Geçerli değerler:** true, false
- **Varsayılan:** `false`
- **Sınıf:** anında

### `neighbour_turns`

En iyi mesajların aynı oturumdaki önceki ve sonraki n mesajını da ekler. En iyi mesajları yerinden etmez, yalnız alttakilerin yerini alır.

- **Ne zaman:** Soru ile cevabın birlikte okunması gerekiyorsa. compact_pack ister.
- **Geçerli değerler:** 0 – 5
- **Varsayılan:** `0`
- **Sınıf:** anında

### `neighbour_top`

Kaç mesajın komşusuna bakılacağı.

- **Ne zaman:** neighbour_turns 0'dan büyükken etkilidir.
- **Geçerli değerler:** 1 – 50
- **Varsayılan:** `5`
- **Sınıf:** anında

## Aday havuzu

### `graph`

Bulunan mesajlardan aynı oturuma ve önceki/sonraki mesaja en fazla iki adım yürüyerek yeni aday toplar.

- **Ne zaman:** Cevap, bulunan mesajın yakınında olabiliyorsa açık kalsın.
- **Geçerli değerler:** true, false
- **Varsayılan:** `true`
- **Sınıf:** anında

### `neighbour_expand`

En yüksek puanlı adaylara embedding olarak benzeyen mesajları da aday yapar.

- **Ne zaman:** Aynı konu farklı sözlerle geçiyorsa.
- **Geçerli değerler:** true, false
- **Varsayılan:** `true`
- **Sınıf:** anında

### `decompose`

Soruyu bağlaç ve virgüllerden parçalara böler, her parçayı ayrıca arar ve sonuçları birleştirir.

- **Ne zaman:** İki ayrı şeyi birden soran sorularda denenebilir.
- **Geçerli değerler:** true, false
- **Varsayılan:** `false`
- **Sınıf:** anında

### `prf`

İlk bulunan üç mesajdaki ayırt edici kelimelerle ikinci bir kelime araması yapar.

- **Ne zaman:** Soru çok kısaysa veya farklı kelimelerle sorulmuşsa denenebilir.
- **Geçerli değerler:** true, false
- **Varsayılan:** `false`
- **Sınıf:** anında

### `relevance_floor`

Sıfırdan büyükse yalnız en iyi puanın bu oranına ulaşan mesajlar girer ve pencere doldurulmaz.

- **Ne zaman:** Amaç daha az token harcamaksa. Gerekli mesajlar da dışarıda kalabilir.
- **Geçerli değerler:** 0.0 – 1.0
- **Varsayılan:** `0.0`
- **Sınıf:** anında

### `mmr`

Birbirine çok benzeyen adayları aşağı iter, çeşitliliği artırır.

- **Ne zaman:** Tekrarlı verilerde denenebilir. cost_packing kapalı olmalıdır.
- **Geçerli değerler:** 0.0 – 1.0
- **Varsayılan:** `0.0`
- **Sınıf:** anında

### `graph_gate`

Yalnız graf üzerinden gelen mesajların puanını, soruya benzerlikleri düşükse kısar.

- **Ne zaman:** Graf alakasız komşular getiriyorsa denenebilir.
- **Geçerli değerler:** 0.0 – 5.0
- **Varsayılan:** `0.0`
- **Sınıf:** anında

## Temel

### `base`

Hafızanın kurulduğu temel. vB3: bu sayfadaki ayarlarla kurulan indeks. vB2: eski vB2 sürümünün indeks metni, sıralayıcısı ve gösterimi. vB2 seçilince ona ait ayarlar sabitlenir; yalnız graph, neighbour_expand, decompose, prf, relevance_floor, mmr, graph_gate ve stale değiştirilebilir.

- **Ne zaman:** Eski vB2 davranışını aynen istiyorsanız. Hazır ayar: vb2.
- **Geçerli değerler:** "vB3", "vB2"
- **Varsayılan:** `"vB3"`
- **Sınıf:** yeniden indeksleme

### `potion_loader`

potion modellerinin nasıl açılacağı. lean: tabloyu diskten gerektikçe okur, az RAM kullanır. library: hazır kitaplığın yükleyicisi. Vektörler aynıdır. Model dosyası beklenenden farklıysa lean uyarı verip kitaplığa döner.

- **Ne zaman:** lean kalsın. Yükleyiciden şüphelenirseniz library ile karşılaştırın.
- **Geçerli değerler:** "lean", "library"
- **Varsayılan:** `"lean"`
- **Sınıf:** anında

## Soruya göre davranış

### `no_match`

Sorunun cevabı hafızada olmayabilirse haber verir. flag: metnin başına bir not ekler, bulduğu mesajları yine verir. empty: yalnız notu verir. Başka kişiyi karıştıran yanıltıcı soruları çoğunlukla yakalamaz. flag notu bütçeyi taşıracaksa daha az mesaj alınarak nota yer açılır; cevaba dosya parçaları da ekleniyorsa bu yapılmaz.

- **Ne zaman:** Modelin hafızada olmayan şeyi uydurmasını azaltmak için. potion-32m ile kullanılamaz.
- **Geçerli değerler:** "off", "flag", "empty"
- **Varsayılan:** `"off"`
- **Sınıf:** anında

### `date_search`

Sorudaki dönemi (geçen hafta, 3 ay önce, in May 2023) tarihe çevirir. boost: o dönemin mesajlarını öne alır. filter: yalnız o döneme bakar. Bir şeyin ne zaman olduğunu soran sorularda sınır koymaz. recall gibi load da bu ayara uyar.

- **Ne zaman:** Geçen hafta ne konuştuk gibi sorular için.
- **Geçerli değerler:** "off", "boost", "filter"
- **Varsayılan:** `"off"`
- **Sınıf:** anında

### `updates`

Bir kişinin ev, iş, okul, telefon, e-posta gibi bilgisi sonradan değiştiyse eski mesajın yanına daha yeni bilginin tarihini yazar ve sığarsa yenisini de getirir. Hiçbir mesajı silmez veya gizlemez.

- **Ne zaman:** Zamanla değişen kişisel bilgilerde. stale ve vB2 temeliyle birlikte kullanılamaz.
- **Geçerli değerler:** "off", "mark"
- **Varsayılan:** `"off"`
- **Sınıf:** anında

## Dosyalar

### `files`

Ana anahtar. Kapalıyken dosya eklenemez, sorularda dosya aranmaz ve aşağıdaki ayarlar etkisizdir. Önceden eklenmiş dosyalar silinmez.

- **Ne zaman:** Hafızaya belge, resim, ses veya müzik de koymak istiyorsanız. Hazır ayarlar: documents, multimodal.
- **Geçerli değerler:** true, false
- **Varsayılan:** `false`
- **Sınıf:** anında

### `files_text`

PDF, Word (DOCX), TXT ve MD dosyalarının yazısını sayfa sayfa okur ve aranabilir yapar.

- **Ne zaman:** Ödev, rapor, not gibi yazılı belgeler için.
- **Geçerli değerler:** true, false
- **Varsayılan:** `false`
- **Sınıf:** anında

### `files_ocr`

Resimdeki ve taranmış PDF sayfasındaki yazıyı okur. PDF için files_text de açık olmalıdır.

- **Ne zaman:** Ekran görüntüsü ve taranmış belge için.
- **Geçerli değerler:** true, false
- **Varsayılan:** `false`
- **Sınıf:** anında

### `files_audio`

Ses kaydındaki ve videodaki konuşmayı yazıya çevirir. WAV dışındaki biçimler için ffmpeg veya macOS'un afconvert aracı gerekir.

- **Ne zaman:** Ders, toplantı ve sesli notlar için.
- **Geçerli değerler:** true, false
- **Varsayılan:** `false`
- **Sınıf:** anında

### `files_photo`

Yazısız fotoğrafı İngilizce sözle bulur. Fotoğrafı anlatmaz; adını, notunu ve yanındaki mesajları verir.

- **Ne zaman:** "red bicycle" gibi aramalar için.
- **Geçerli değerler:** true, false
- **Varsayılan:** `false`
- **Sınıf:** anında

### `files_music`

Müzik dosyasının adını, sanatçısını, albümünü, süresini ve yanındaki mesajları kaydeder. Sesi çözümlemez.

- **Ne zaman:** Paylaşılan şarkıları hatırlamak için.
- **Geçerli değerler:** true, false
- **Varsayılan:** `false`
- **Sınıf:** anında

### `files_keep`

Dosyanın aslı. copy: hafızanın yanındaki klasöre kopyalanır. path: yalnız yeri yazılır. none: saklanmaz, yalnız çıkarılan yazı kalır.

- **Ne zaman:** Yer önemliyse none; aslına sonra da ulaşmak istiyorsanız copy.
- **Geçerli değerler:** "copy", "path", "none"
- **Varsayılan:** `"copy"`
- **Sınıf:** anında

### `files_max_mb`

Bir dosyanın en çok kaç MB olabileceği. Büyük dosya reddedilir.

- **Ne zaman:** Disk veya süre sınırlıysa düşürün.
- **Geçerli değerler:** 1 – 4096
- **Varsayılan:** `100`
- **Sınıf:** anında

### `files_audio_language`

Ses kaydında konuşulan dil. auto: model kendisi seçer.

- **Ne zaman:** Dili biliyorsanız yazın; yanlış dil seçilmesini önler.
- **Geçerli değerler:** "auto" veya dil kodu ("tr", "en" ...)
- **Varsayılan:** `"auto"`
- **Sınıf:** anında

## Otomatik seçim

### `autopreset`

Deneysel. Her soruda hazır ayarı kendisi seçer. rules: sorunun sözlerine, pencereye ve konuşmacılara bakan basit kurallar. cascade (deneysel): hızlı arama kararsızsa aynı soruyu ikinci, daha güçlü indekste de arar.

- **Ne zaman:** Farklı türde sorular geliyorsa veya kaynak sınırlıysa. Ayrıntı: docs/OTOMATIK-SECIM.md.
- **Geçerli değerler:** "off", "rules", "cascade"
- **Varsayılan:** `"off"`
- **Sınıf:** anında

### `autopreset_allow`

Yalnız buradaki hazır ayarlar seçilebilir. Boşsa hepsi adaydır.

- **Ne zaman:** Seçimi birkaç denenmiş ayarla sınırlamak için.
- **Geçerli değerler:** preset adları (liste veya virgüllü metin)
- **Varsayılan:** `""`
- **Sınıf:** anında

### `autopreset_ban`

Buradaki hazır ayarlar hiçbir durumda seçilmez; yedek seçimde ve cascade'de de kullanılmaz.

- **Ne zaman:** Bir ayarı kesin olarak dışarıda tutmak için.
- **Geçerli değerler:** preset adları (liste veya virgüllü metin)
- **Varsayılan:** `""`
- **Sınıf:** anında

### `autopreset_max_heavy`

cascade'de son 20 sorunun en çok ne kadarının ikinci indekse gidebileceği.

- **Ne zaman:** Ortalama süreyi sınırlamak için.
- **Geçerli değerler:** 0.0 – 1.0
- **Varsayılan:** `0.25`
- **Sınıf:** anında

### `max_ram_mb`

RAM ihtiyacı bunu aşan hazır ayarlar seçilmez. 0: elle sınır yok, yalnız boş RAM'e bakılır.

- **Ne zaman:** Küçük cihazlarda veya RAM başka işlere de gerekiyorsa.
- **Geçerli değerler:** 0 veya üstü (MB)
- **Varsayılan:** `0`
- **Sınıf:** anında

### `max_latency_ms`

Soru başına süresi bunu aşan hazır ayarlar seçilmez. 0: sınır yok.

- **Ne zaman:** Cevap süresi önemliyse. Önce calibrate ile bu cihazda ölçün.
- **Geçerli değerler:** 0 veya üstü (ms)
- **Varsayılan:** `0.0`
- **Sınıf:** anında

### `second_embedder`

Hafızayı ikinci bir modelle de indeksler ve ayrı bir dosyada tutar. Kayıt yavaşlar, dosya büyür.

- **Ne zaman:** Yalnız cascade kullanacaksanız.
- **Geçerli değerler:** "off", "gemma"
- **Varsayılan:** `"off"`
- **Sınıf:** yeniden indeksleme
