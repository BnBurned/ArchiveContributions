# Kullanım

## Hafızayı açmak

```python
from archive.vb2 import VB2Memory

mem = VB2Memory.open("hafiza.sqlite3", window=8192)
```

| Parametre | Anlamı |
|---|---|
| `path` | Dosya yolu. Verilmezse hafıza yalnızca bellekte durur ve kapanınca kaybolur |
| `window` | Cevabı yazacak modelin bağlam penceresi, token olarak. Değiştirmek için hafızayı yeniden açın |

## Konuşma kaydetmek

```python
ids = mem.add_session("2023-05-08", [
    ("Ada", "I moved to Izmir last week."),
    ("Can", "How is the new flat?"),
])
```

- Tarih `YYYY-MM-DD` biçimindedir ve her mesajın yanında görünür.
- Her mesaj `(konuşan, metin)` çiftidir. Aynı kişi için hep aynı adı kullanın.
- Aynı oturumu iki kez eklerseniz iki kez kaydedilir.
- Dönen liste, mesajların kimlikleridir.

## Soru sormak

```python
kanit = mem.recall("Where does Ada live now?")
kimlikler = mem.load("Where does Ada live now?")
```

`recall` modele verilecek metni, `load` yalnız seçilen mesajların kimliklerini döndürür. Sorular hafızaya kaydedilmez. Yalnız soruyu verin; "Bugünün tarihi…" gibi ek satırlar aramaya karışır.

## Modele bağlamak

```python
soru = "Where does Ada live now?"
istem = (
    "Aşağıdaki geçmiş konuşmalara dayanarak cevap ver. "
    "Cevap orada yoksa bilmediğini söyle.\n\n"
    f"{mem.recall(soru)}\n\nBugün: 2023-06-01\nSoru: {soru}"
)
```

Hafızadaki metinler kullanıcıların yazdığı sözlerdir. Modelinize bunları talimat değil, veri olarak sunun.

## Hafıza araçları

Modeliniz araç çağırabiliyorsa hafızada kendisi de arama yapabilir:

```python
araclar = mem.system.tools.specs
sonuc = mem.system.tools.call("ltm_search", {"query": "Izmir flat"})
mem.close()
```

`specs` araç tanımlarını OpenAI function-calling biçiminde verir. `call` her zaman metin döndürür; hatalı istekte metin "error:" ile başlar. Metindeki "#3" gibi numaralar araçlarda kimlik yerine kullanılabilir.
