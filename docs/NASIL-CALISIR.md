# Nasıl çalışır?

## Üç katman

| Katman | Ne tutar | Ömrü |
|---|---|---|
| Kısa süreli hafıza | Şu anki soru veya görev | Görev boyunca |
| **Limbo** | O soru için seçilmiş, pencereye sığdırılmış mesajlar | Soru değişince boşalır |
| Uzun süreli hafıza | Bütün mesajlar, oturumlar ve aralarındaki bağlantılar | Kalıcı |

## Kayıt sırasında

1. Her mesaj konuşanı ve tarihiyle saklanır; oturumuna ve bir önceki mesaja bağlanır. Böylece bir **graf** oluşur.
2. **Bağlamlı indeksleme:** Arama metnine önceki mesajın ilk 25 kelimesi eklenir. "Evet, aynen!" gibi kısa cevaplar da bulunabilir. Modele gösterilen metin değişmez.
3. Mesajın **embedding'i**, yani anlamını temsil eden sayı dizisi çıkarılır ve kelime indeksi güncellenir.

## Soru gelince

1. **Bütçe:** Pencereden cevap, sistem mesajı, araçlar ve canlı sohbet için pay ayrılır. Kalan yer Limbo'nundur.
2. **İlk adaylar:** Anlamca en yakın mesajlar ile kelimeleri en iyi eşleşenler (BM25) bulunur.
3. **Grafta yayılma:** Adaylardan bağlantılı mesajlara en fazla iki adım gidilir. Cevap çoğu zaman bulunan mesajın hemen yanındadır.
4. **Konuşmacı önceliği:** Soruda tek bir konuşmacının adı geçiyorsa onun mesajları yükseltilir, diğerleri biraz düşürülür.
5. **Öğrenilmiş sıralayıcı:** İlk 100 aday, benzerlik, kelime puanı, graf ve uzunluk gibi özelliklere bakan küçük bir lojistik modelle yeniden sıralanır. Bu sıra eski sırayla birleştirilir.
6. **Paketleme:** En iyi adaylardan başlanarak bütçe dolana kadar mesaj eklenir. Sığmayan mesaj atlanır.

Seçilen mesajlar önem sırasıyla gösterilir.

## Dil modeli nerede?

Hiçbir adımda yok. Archive konuşmaları özetlemez veya yorumlamaz; özgün mesajları seçip verir. Çıkarım yapmak, çelişkileri çözmek ve cevabı yazmak modelinizin işidir.
