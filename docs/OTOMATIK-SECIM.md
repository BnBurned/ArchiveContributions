# Otomatik seçim

Otomatik seçim iki ayrı karar verir:

| Karar | Ne zaman | Neye bakar |
|---|---|---|
| Hangi modelle kayıt yapılacak? | Yeni hafıza açılırken, bir kez | RAM, süre sınırı, makinedeki modeller, yasaklar |
| Bu soruda hangi preset? | Her soruda | Sorunun sözleri, pencere, konuşmacılar, kaynaklar, yasaklar |

```python
from archive.vb3_aio import AIOMemory

mem = AIOMemory.open(
    "oto.sqlite3",
    config="auto",
    autopreset="rules",
    autopreset_ban=["precise"],
    max_ram_mb=200,
)
mem.add_session("2023-05-08", [("Ada", "I finally adopted a cat yesterday!")])
print(mem.recall("When did Ada adopt the cat?"))
print(mem.picked)        # açılışta seçilen ayar, nedeni ve elenenler
print(mem.last_route())  # son soruda seçilen ayar, nedeni ve elenenler
```

Varsayılan `autopreset = "off"` iken bunların hiçbiri çalışmaz.

## Yeni hafıza açılırken

`config="auto"` verilirse veya `autopreset` açık olup hazır ayar belirtilmezse model yüklenmeden önce seçim yapılır. Sıra, güçlüden hafife doğrudur:

`gemma` → `compact` → `fast` → `small` → `micro` → `medium` → `nano`

Yasaklı olmayan, modeli makinede bulunan ve sınırlara sığan ilk ayar kullanılır. `medium` henüz doğrulanmadığı için diğer küçük modellerden sonra gelir.

- Seçim verinizin dilini bilmez. Veriniz İngilizce değilse küçük modelleri yasaklayın: `autopreset_ban=["small", "micro", "medium", "nano"]`.
- Var olan bir dosyanın modeli değişmez; dosya kendi indeksiyle açılır.

## Her soruda

1. Yasaklılar ve izin listesi dışındakiler çıkar.
2. Modeli makinede olmayanlar çıkar. Hiçbir şey indirilmez.
3. RAM veya süre sınırını aşanlar çıkar.
4. Hafızanın indeksiyle uyuşmayanlar çıkar. Örneğin potion ile yazılmış bir hafızada gemma ayarları kullanılamaz.
5. Kalanlar arasından kurallar seçer. Kural uymazsa hafızanın kendi ayarı, o da elenmişse en ucuz izinli ayar kullanılır.

| Kural | Koşul | Tercih |
|---|---|---|
| Zaman, büyük pencere | "when", "how long", "before" gibi sözler ve en az 16k pencere | `temporal`, sonra `compact`, `potion` |
| Zaman | Aynı sözler, daha küçük pencere | Tarihleri hesaplayan bir ayar |
| Büyük pencere | En az 16k | `max_recall_16k` |
| Rol | Konuşmacılar user ve assistant | `assistant_chat` |
| Çıkarım | "would", "likely", "why did" gibi sözler | `inference` |
| Grup | İkiden çok konuşmacı | `group_chat` |

Kurallar İngilizce sözleri tanır. Elle verdiğiniz ayarlar her zaman seçilen presetin üstünde kalır. Seçim yalnız o soru için geçerlidir; `mem.settings()` değişmez.

Yalnız aynı indeksteki ayarlar arasında geçiş yapılabildiği için birçok soruda hafızanın kendi ayarı kalır. Kurallar bir kalite garantisi değildir.

## Yasaklamak ve sınırlamak

```toml
autopreset = "rules"
autopreset_ban = ["precise", "gemma"]
autopreset_allow = []
max_ram_mb = 200
max_latency_ms = 10
```

- **Yasak kesindir.** Yasaklı ayar yedek olarak veya cascade'de de kullanılmaz.
- Yasak, presetin adına uygulanır. `gemma` modelini tümüyle dışarıda tutmak için onu kullanan bütün adları yasaklayın: `gemma`, `max_recall`, `max_recall_16k`, `group_chat`, `temporal`, `multi_evidence`, `inference`.
- Ayar dosyanızda `embedder` yazıyorsa model elle seçilmiş sayılır. Modeli de program seçsin istiyorsanız sınırları yukarıdaki gibi doğrudan `open` içinde verin.
- `max_ram_mb`, bilinen ölçümlere göre seçim yapar; işletim sistemi düzeyinde bir sınır koymaz. Gerçek kullanım verinin büyüklüğüyle biraz değişir, pay bırakın.

## Kaynak ölçümü

Pakette başka bir bilgisayarda alınmış başvuru değerleri vardır. Kendi cihazınızda ölçün:

```bash
python -m archive.autopreset calibrate
```

Bundan sonra seçim bu ölçümlere dayanır. Boş RAM okunamazsa sınırsız sayılmaz; yalnız küçük ayarlar seçilir.

Durumu görmek ve bir soruyu denemek için:

```bash
python -m archive.autopreset status --max-ram-mb 200
```

```bash
python -m archive.autopreset explain "When did Ada adopt the cat?" --window 16384
```

## Cascade (deneysel)

`cascade`, hızlı arama kararsız kaldığında aynı soruyu ikinci ve daha güçlü bir indekste de arar.

```python
mem = AIOMemory.open("cift.sqlite3", config="compact", autopreset="cascade", second_embedder="gemma")
```

1. Soru önce hızlı indekste aranır.
2. Anlam araması ile kelime aramasının ilk sonuçları çok farklıysa veya güçlü adaylar pencereye sığmayıp puanlar birbirine çok yakınsa arama kararsız sayılır.
3. Kararsız soru gemma indeksinde yanıtlanır.

`autopreset_max_heavy`, son sorular içinde ikinci indekse gidebilecek payı sınırlar. İkinci indeks `<dosya>.second.sqlite3` adıyla ayrı durur; hafızayı taşırken iki dosyayı da kopyalayın. Kayıt iki kez yapıldığı için yavaşlar. İkinci indeks yoksa, yasaklıysa veya RAM'e sığmıyorsa yalnız kurallar çalışır.

Deneysel olduğu için önemli bir işte kullanmadan önce kendi verinizde sınayın.

## Hatalar

| Hata | Anlamı |
|---|---|
| `yeni hafıza için uygun hazır ayar yok` | Yasaklar ve sınırlar bütün ayarları eledi; mesaj her birinin nedenini yazar |
| `hiçbir hazır ayar kullanılamıyor` | Aynı durum, var olan bir hafızada |
| `unknown preset(s)` | Yasak veya izin listesinde bilinmeyen ad |
| `second_embedder must differ from embedder` | İkinci model birinciyle aynı |

## Sınırlar

- Süre değerleri ortalamadır, garanti değildir. Gerçek zamanlı denetim döngüsüne koymayın.
- Kurallar sorunun anlamını değil, sözlerini tanır; yanılabilir. `last_route()` ile denetleyin.
