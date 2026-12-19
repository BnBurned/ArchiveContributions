# Sorun giderme

**`model2vec is not installed`.** `pip install -e ".[embed]"` komutunu çalıştırın.

**Model inmiyor.** İnternet bağlantısını ve `HF_HUB_OFFLINE` değişkenini kontrol edin. İnternetsiz cihaz için [Kurulum](KURULUM.md) sayfasına bakın.

**Beklediğim mesaj gelmiyor.** Sırayla deneyin: hafızayı daha büyük `window` ile açın, sorudaki adların kayıttaki adlarla aynı olduğuna bakın, soruya eklediğiniz ek satırları çıkarın.

**İlk soru yavaş.** Model ilk kullanımda belleğe yüklenir. Uygulama açılırken bir kez boş bir arama yapın.

**Metin bütçeden uzun görünüyor.** Token sayısı metnin uzunluğundan tahmin edilir. Modelinizin kendi sayacı daha yüksek çıkarsa `window` değerini biraz küçültün.

**Dosya başka bir sürümde açılmıyor.** vB2 ve vB3 dosyaları birbirinin yerine kullanılamaz. Konuşmaları yeni sürümde yeniden kaydedin.

## Sınırlar

- Archive özgün mesajları bulur. Cevap yazmaz, özet çıkarmaz ve çelişki çözmez.
- Öğrenilmiş sıralayıcı isimli kişilerin kısa mesajlı sohbetleriyle eğitildi. Uzun asistan cevapları gibi farklı verilerde vB3 sürümlerini tercih edin.
- "yesterday" gibi sözler hesaplanmış tarihe çevrilmez; yalnız mesajın kendi tarihi görünür.
- Tek bir mesajı silme veya düzeltme komutu yoktur. Silinmesi gereken veriler için konuşmaları o mesaj olmadan yeni bir dosyaya kaydedin ve eski dosyayı silin.
- Hafıza dosyası şifrelenmez ve özgün konuşmaları içerir. Dosya erişimini kendiniz koruyun.
- Süre garantisi vermez. Gerçek zamanlı denetim işlerinde kullanılmamalıdır.
