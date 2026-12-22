# vB5'te neler düzeldi?

vB5 yeni bir özellik ailesi eklemez; vB4.3'teki hataları düzeltir. Dosya biçimi, ayarlar ve hazır ayarlar aynıdır. Yükseltirken dikkat edilecekler [Sorun giderme](SORUN-GIDERME.md#vb43ten-yükseltmek) sayfasındadır.

## Silme ve düzeltme

| Sorun | Şimdi |
|---|---|
| `forget` çağrısında `file` ile `user` birlikte verilince o kullanıcının bütün verisi siliniyordu | Yalnız belirtilen dosya silinir |
| Yalnız `file` ile `dry_run=True` verilince dosya yine siliniyordu | Hiçbir şey silinmez, neyin silineceği sayılır |
| `ids` tek bir metin olarak verilince harf harf okunuyor, istenen mesaj silinmiyordu | Tek kimlik sayılır |
| `edit` her zaman düzeltilen mesajın bütün kimliklerini döndürmüyordu | Mesajın (ve parçalarının) kimliklerini döndürür |

## Kaydetme ve dosyalar

| Sorun | Şimdi |
|---|---|
| Yolunda `#`, `?` veya `%` bulunan hafıza dosyası yeniden açılamayabiliyordu | Bu karakterler artık sorun çıkarmaz |
| Yarıda kalan `reindex` yeni dosyayı geride bırakıyor, aynı adla tekrar denenemiyordu | O denemenin oluşturduğu dosyalar kaldırılır; eski dosyaya dokunulmaz |
| vB2 temelinden `reindex` ile çıkarken uzun mesajların sonu arama dışı kalıyordu | Uzun mesajlar parçalara bölünerek korunur |
| `{"role": ..., "content": ...}` biçimindeki mesaj hata vermeden anahtar adları olarak kaydediliyordu | Doğru okunur; yalnız araç çağıran mesajlar atlanır, resim, ses ve dosyanın yerine işaret konur. Tanınmayan biçim `ValueError` verir |

## Arama ve metin

| Sorun | Şimdi |
|---|---|
| Çok uzun soruda hiç mesaj gelmeyebiliyor veya hata alınıyordu | Yine bir miktar mesaj gelir |
| `load`, `date_search` ayarını dikkate almıyordu | Dikkate alır |
| `no_match` notu eklenince metin bütçeyi aşabiliyordu | Nota yer açılır (cevaba dosya parçaları eklenmiyorsa) |
| 16k veya 64k sınırının biraz üstündeki pencerede mesajlara, sınırdakinden daha az yer kalıyordu | Pencere büyüdükçe mesajlara kalan yer azalmaz |
| Aynı günün farklı oturumlarındaki mesajlar iç içe diziliyordu | Her oturum bir arada kalır |
| Dosyadaki hafızada `bm25` kapalıyken kelime puanına başka kullanıcıların mesajları da katılıyordu; `prf` de bellekteki hafızadan farklı ağırlık veriyordu | Yalnız o kullanıcının mesajları sayılır |
| Ana soru için kelime araması bir aramada iki kez yapılıyordu | Bir kez yapılır |
| Bir mesajın içine yazılan başlık benzeri satır, gerçek başlık gibi görünebiliyordu | Böyle satırların başına `> ` konur |
| `mem.system.tools.call`, diğer işlemlerin kullandığı kilidi almıyordu | Aynı kilidi kullanır |

## Tarihler

| Sorun | Şimdi |
|---|---|
| "twenty five", "yirmi beş", "two hundred" gibi bileşik sayılar tam okunmuyordu | Tam okunur |
| "2-3 weeks ago", "half a year ago" gibi kısmi ifadelerin bir parçasından yanlış tarih çıkabiliyordu | Böyle ifadelere tarih yazılmaz |
| Yılı söylenmeyen günlere ("May 3") ve "a few weeks ago" gibi belirsiz sözlere tahminle tarih yazılıyordu | Tarih tahmin edilmez; böyle sözler olduğu gibi kalır |
| Gece geç saatte başlayan oturumun son mesajları ertesi güne sayılabiliyordu | Oturumun gününde kalır |
