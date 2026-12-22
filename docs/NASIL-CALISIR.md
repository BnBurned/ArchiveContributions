# Nasıl çalışır?

## Üç katman

| Katman | Ne tutar | Ömrü |
|---|---|---|
| Kısa süreli hafıza | Şu anki soru veya görev | Görev boyunca |
| **Limbo** | O soru için seçilmiş, pencereye sığdırılmış mesajlar | Soru değişince boşalır |
| Uzun süreli hafıza | Bütün mesajlar, oturumlar ve aralarındaki bağlantılar | Kalıcı |

Limbo, uzun süreli hafıza ile model arasındaki tezgâhtır: her soruda boşaltılır, yalnız o soruya gerekenler konur.

## Kayıt sırasında

1. Oturum için bir düğüm, her mesaj için ayrı bir düğüm oluşturulur. Mesaj konuşanı ve tarihiyle saklanır.
2. Uzun mesajlar parçalara bölünür.
3. Her mesaj oturumuna ("in session") ve bir önceki mesaja ("next") bağlanır. Böylece bir **graf** oluşur.
4. Mesajın **embedding'i**, yani anlamını temsil eden sayı dizisi çıkarılır.
5. Kelime indeksi güncellenir.
6. `Archive`, özgün konuşmayı da saklar; `reindex` bunu kullanır.
7. "yesterday" gibi sözlerin tarihi burada bir kez hesaplanıp saklanır; soru sırasında yeniden hesaplanmaz.

Bu adımların hepsi tek işlemdir. Biri başarısız olursa hiçbiri dosyaya yazılmaz.

## Soru gelince

### 1. Bütçe

Pencereden cevap, sistem mesajı, araç tanımları ve canlı sohbet için pay ayrılır. Kalan yer Limbo'nundur. Token sayısı, dil modeline bağlı kalmamak için metnin uzunluğundan tahmin edilir.

### 2. İlk adaylar

İki arama birlikte çalışır:

- **Anlam araması**, embedding'i soruya en yakın mesajları bulur. "Adopted a pet" ile "got a cat" gibi farklı sözleri yakalar.
- **Kelime araması** (BM25), ortak kelimeleri arar. İsimler ve özel terimlerde güçlüdür.

### 3. Grafta yayılma

Bulunan mesajlardan bağlantılar üzerinden en fazla iki adım gidilir. Cevap çoğu zaman bulunan mesajın hemen öncesinde veya sonrasındadır. Adım arttıkça puan azalır.

### 4. Puanlama

Anlam, kelime ve graf puanları toplanır. Soruda tek bir konuşmacının adı varsa **konuşmacı önceliği** onun mesajlarını yükseltir. İsteğe bağlı sıralayıcılar bu listeyi yeniden düzenler:

| Sıralayıcı | Nasıl çalışır | Bedeli |
|---|---|---|
| Öğrenilmiş sıralayıcı | Hazır puanlara bakan küçük bir model | Çok az süre |
| Reranker | Soru ile mesajı birlikte okuyan ayrı bir model | Belirgin süre ve model dosyası |

### 5. Paketleme

En iyi adaydan başlanır ve bütçe dolana kadar mesaj eklenir. `cost_packing` açıksa uzun mesajların kapladığı yer de hesaba katılır. Sığmayan mesaj atlanır, sıradakine bakılır.

Bir istisna vardır: soru bütçede yer bırakmayacak kadar uzunsa, boş bir soruya ayrılacak payın üçte biri kadar mesaj yine konur.

### 6. Gösterim

Seçilen mesajlar zaman sırasına dizilir. Göreli tarihlerin yanına hesaplanmış tarih yazılır: `yesterday [2023-05-07]`.

- Aynı güne ait oturumlar birbirine karışmaz; her oturumun mesajları kendi sırasıyla bir arada durur.
- Gece yarısını geçen bir oturum, başladığı günün oturumu sayılır.
- Tarih tahmin edilmez. "2-3 weeks ago" gibi kısmi, "a few weeks ago" veya "birkaç gün önce" gibi belirsiz sözlere ve yılı söylenmemiş günlere ("May 3") tarih yazılmaz. Mesajın kendi tarihi her durumda görünür.
- Bir mesajın içindeki, düzen satırına benzeyen satırların (`[memory] ...` gibi) başına gösterimde `> ` konur. Saklanan metin değişmez. Bu bir güvenlik önlemi sayılmaz; metni modelinize yine veri olarak sunun.

Olağan biçim:

```
[memory] Ada @ 2023-05-08 (#1)
  I finally adopted a cat yesterday [2023-05-07]!
```

Kısa paket (`compact_pack`):

```
# 2023-05-08
Ada: I finally adopted a cat yesterday [2023-05-07]!
Can: That's great, what is the name?
```

Kısa pakette etiketler tekrarlanmaz, boşalan yere başka mesajlar girer. `neighbour_turns` açıksa en iyi mesajların öncesi ve sonrası da eklenir. Sıra şöyledir: önce en iyi mesajlar, sonra onların komşuları, en son listenin geri kalanı.

## Vektörler neden karışmaz?

Her embedding modeli kendi sayı uzayını kullanır; birinin vektörü diğeriyle karşılaştırılamaz. Bu yüzden dosya hangi modelle yazıldığını saklar ve başka bir modelle açılmayı reddeder. Modeli değiştirmek için `reindex` gerekir.

## Kullanıcılar neden karışmaz?

Her kullanıcı kendi görünümüyle çalışır: aday toplama, kelime istatistikleri, graf ve konuşmacı adları yalnız onun mesajlarından hesaplanır. Bu yüzden başka bir kullanıcının verisi sonuca girmediği gibi sıralamayı da etkilemez.

## Silme nasıl çalışır?

Mesajın metni, vektörü, kelime indeksi, bağlantıları, eski sürümleri ve saklanan özgün hali birlikte silinir. Ortadan bir mesaj silinince önceki ve sonraki birbirine bağlanır. Mesaj numaraları yeniden kullanılmaz.

## Dil modeli nerede?

Hiçbir adımda yok. Archive, konuşmaları özetlemez veya yorumlamaz; özgün mesajları seçip verir. Bu sayede kayıt ucuzdur ve özetleme hatası oluşmaz. Buna karşılık çıkarım yapmak, çelişkileri çözmek ve cevabı yazmak modelinizin işidir.
