# Sorun giderme

## Hata mesajları

| Mesaj | Anlamı | Çözüm |
|---|---|---|
| `unknown switch ...` | Ayar adı yanlış | Mesajdaki benzer adlara veya [Ayarlar](AYARLAR.md) sayfasına bakın |
| `... is outside [...]` | Değer izin verilen aralığın dışında | Aralık içinde bir değer verin |
| `... was indexed with embedder=...` (`IndexMismatch`) | Dosya başka bir kayıt ayarıyla yazılmış | O ayarı vermeden açın veya `reindex` ile yeni dosya kurun |
| `... was not written by AIOMemory` | Dosya başka bir sürümle yazılmış | Yazan sürümle açın; AIO için konuşmaları yeni bir dosyaya kaydedin |
| `learned_ranker: no trained model ...` | Bu embedder için eğitilmiş sıralayıcı yok | `learned_ranker` ayarını kapatın |
| `learned_ranker and reranker are both on` | İki sıralayıcı birden açık | Birini kapatın |
| `reindex: ... already exists` | Yeni dosya adı kullanılıyor | Başka bir ad verin |
| `... is not on this machine and is never downloaded automatically` | Model dosyası yok | Mesajdaki `python -m archive.models download ...` komutunu çalıştırın |
| `checksum mismatch`, `incomplete` | İnen dosya bozuk veya yarım | Komutu yeniden çalıştırın; bozuk dosya bırakılmaz |
| `... is not installed` | Embedding kitaplığı eksik | `pip install -e ".[embed]"` |
| `reranker='light' needs ...` ve benzerleri | Reranker modeli yok | Mesajdaki indirme komutunu çalıştırın |

Otomatik seçimin hataları [kendi sayfasında](OTOMATIK-SECIM.md#hatalar) anlatılır.

Ayar hatalarının hepsi `SettingError` türündendir; `IndexMismatch` de buna dahildir.

## Sık karşılaşılanlar

**Beklediğim mesaj gelmiyor.** Sırayla deneyin: pencereyi büyütün, sorudaki adların kayıttaki adlarla aynı olduğuna bakın, soruya eklediğiniz ek satırları çıkarın, `gemma` ile yeniden indeksleyin.

**İlk soru yavaş.** Model ilk kullanımda belleğe yüklenir. Uygulama açılırken bir kez boş bir arama yapın.

**RAM yetmiyor.** `potion` modeli açılırken dosyasından çok daha fazla yer kaplar. İngilizce veride `small` veya `micro`, hiç model istemiyorsanız `nano` ayarıyla yeni bir hafıza kurun.

**Aranan metin bütçeden uzun görünüyor.** Token sayısı tahmindir. Modelinizin kendi sayacı daha yüksek çıkarsa `window` değerini biraz küçültün.

**Tarihler yanlış hesaplanıyor.** `add_session` çağrısındaki tarihi kontrol edin; göreli sözler ona göre çözülür.

**Ayarım yeniden açınca kayboldu.** `set` ile yapılan değişiklikler dosyaya yazılmaz. Bir `.toml` dosyası kullanın.

## Sınırlar

- Archive özgün mesajları bulur. Cevap yazmaz, özet çıkarmaz ve iki mesaj arasındaki çelişkiyi çözmez.
- `AIOMemory` içinde tek bir mesajı silme veya düzeltme komutu yoktur. Silinmesi gereken veriler için konuşmaları o mesaj olmadan yeni bir dosyaya kaydedin ve eski dosyayı silin.
- Hafıza dosyası şifrelenmez ve özgün konuşmaları içerir. Kişisel veri saklıyorsanız dosya erişimini kendiniz koruyun.
- Göreli tarihler İngilizce ve Türkçe kalıplarla çözülür, diğer dillerde yalnız mesaj tarihi görünür.
- Süre garantisi vermez. Gerçek zamanlı denetim işlerinde kullanılmamalıdır.
