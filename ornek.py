"""Örnek: kaydet, ekle, sor, düzelt, sil, kullanıcı ayır.

python ornek.py            model dosyası gerektirmeyen "nano" ayarı
python ornek.py potion     başka bir hazır ayar (önce: python -m archive.models download --preset potion)
"""
import sys

from archive.vb42 import Archive

with Archive.open(window=4096, config=sys.argv[1] if len(sys.argv) > 1 else "nano") as mem:
    mem.add_session("2023-05-08", [("Ada", "I finally adopted a cat yesterday!"),
                                   ("Can", "That's great, what is the name?")], sid="s1")
    mem.add_turns("s1", [("Ada", "Pamuk. She is white and very shy.")])
    print(mem.recall("What is the name of Ada's cat?"))

    mem.edit("s1:00002", "Duman. He is grey and very shy.")
    print("\nDüzeltince:", "Duman" in mem.recall("What is the name of the cat?"))
    print("Silince:", mem.forget(ids=["s1:00002"])["turns"], "mesaj silindi")

    ali = mem.for_user("ali")
    print("Ali başkasının kedisini görüyor mu:", "cat" in ali.recall("cat"))
