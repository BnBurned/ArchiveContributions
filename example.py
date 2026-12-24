"""Example: save, add, ask, correct, delete, separate users.

python example.py            default setting (EmbeddingGemma 8 bit, models/gemma-8)
python example.py temporal   another preset
"""
import sys

from archive.vb7 import Archive

with Archive.open(window=4096, config=sys.argv[1] if len(sys.argv) > 1 else "gemma") as mem:
    mem.add_session("2023-05-08", [("Ada", "I finally adopted a cat yesterday!"),
                                   ("Can", "That's great, what is the name?")], sid="s1")
    mem.add_turns("s1", [("Ada", "Pamuk. She is white and very shy.")])
    print(mem.recall("What is the name of Ada's cat?"))

    mem.edit("s1:00002", "Duman. He is grey and very shy.")
    print("\nAfter the correction:", "Duman" in mem.recall("What is the name of the cat?"))
    print("After the deletion:", mem.forget(ids=["s1:00002"])["turns"], "messages deleted")

    ali = mem.for_user("ali")
    print("Does Ali see the other user's cat:", "cat" in ali.recall("cat"))
