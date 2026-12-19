"""vB2 örneği: iki oturum kaydet, bir soru sor. Çalıştır: python ornek_vb2.py"""
import time

from archive.vb2 import VB2Memory

mem = VB2Memory.open(window=4096)
mem.add_session("2023-05-08", [
    ("Ada", "I finally adopted a cat yesterday!"),
    ("Can", "That's great, what is the name?"),
    ("Ada", "Pamuk. She is white and very shy."),
])
mem.add_session("2023-06-02", [
    ("Can", "I started a pottery class last week."),
    ("Ada", "Nice, I only have time for running these days."),
])
mem.recall("warm up")  # ilk çağrı modeli ısıtır
t = time.perf_counter()
block = mem.recall("What is the name of Ada's cat?")
print(block)
print(f"\n{(time.perf_counter() - t) * 1000:.1f} ms")
