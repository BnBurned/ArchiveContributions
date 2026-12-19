"""Örnek: iki oturum kaydet, bir soru sor.

python ornek_vb3.py            model dosyası gerektirmeyen "nano" ayarı
python ornek_vb3.py potion     başka bir hazır ayar (modeli önce indirin: python -m archive.models download --preset potion)
"""
import sys
import time

from archive.vb3_aio import AIOMemory

mem = AIOMemory.open(window=4096, config=sys.argv[1] if len(sys.argv) > 1 else "nano")
mem.add_session("2023-05-08", [
    ("Ada", "I finally adopted a cat yesterday!"),
    ("Can", "That's great, what is the name?"),
    ("Ada", "Pamuk. She is white and very shy."),
])
mem.add_session("2023-06-02", [
    ("Can", "I started a pottery class last week."),
    ("Ada", "Nice, I only have time for running these days."),
])
mem.recall("warm up")  # ilk arama modeli ısıtır
t = time.perf_counter()
block = mem.recall("What is the name of Ada's cat?")
print(block)
print(f"\n{(time.perf_counter() - t) * 1000:.1f} ms")
