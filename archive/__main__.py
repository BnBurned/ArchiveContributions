"""python -m archive demo [--embedder hashing|model2vec] [--profile small-8k]

Walks a small bilingual scenario through the three tiers and prints what the
model would see at each point: two tasks, a step refocus, a long-term search
and the access history that long-term memory keeps.
"""

from __future__ import annotations

import argparse

from archive.contracts import NodeKind
from archive.core import MemorySystem


def build(ms: MemorySystem) -> None:
    r = ms.remember
    r(
        "Orion projesi",
        "Okul robotik takımının otonom rover projesi.",
        NodeKind.ENTITY,
        node_id="orion",
        lang="tr",
    )
    r(
        "Lidar kalibrasyonu",
        "Rover'ı düz zemine koy, lidar_cal.py çalıştır, ofseti kaydet.",
        NodeKind.SKILL,
        node_id="lidar_cal",
        lang="tr",
    )
    r(
        "lidar_cal.py",
        "Kalibrasyon betiği; ROS 2 Humble gerektirir.",
        NodeKind.ENTITY,
        node_id="lidar_script",
        lang="tr",
    )
    r(
        "ROS 2 Humble",
        "Robot middleware release used by the rover.",
        NodeKind.ENTITY,
        node_id="ros2",
        lang="en",
    )
    r("Elif", "Orion yazılım sorumlusu.", NodeKind.ENTITY, node_id="elif", lang="tr")
    r(
        "Science fair poster",
        "A1 poster for the regional science fair, due in May.",
        NodeKind.ENTITY,
        node_id="poster",
        lang="en",
    )
    r(
        "Poster layout",
        "Title band, three result panels, QR code to the repo, 40 pt minimum.",
        NodeKind.SKILL,
        node_id="poster_layout",
        lang="en",
    )
    r(
        "Canva",
        "Design tool the team uses for posters.",
        NodeKind.ENTITY,
        node_id="canva",
        lang="en",
    )
    for src, rel, dst in [
        ("orion", "gerektirir", "lidar_cal"),
        ("lidar_cal", "kullanır", "lidar_script"),
        ("lidar_script", "requires", "ros2"),
        ("elif", "works on", "orion"),
        ("poster", "follows", "poster_layout"),
        ("poster_layout", "made with", "canva"),
    ]:
        ms.relate(src, rel, dst)
    ms.log("user", "Elif dedi ki lidar her açılışta kayıyor.", mentions=("elif", "lidar_cal"))


def show(title: str, ms: MemorySystem) -> None:
    pack = ms.context()
    b = pack.budget
    print(f"\n===== {title} =====")
    print(
        f"window={b.window} stm={b.stm_tokens} limbo_budget={b.limbo_tokens} "
        f"used={pack.tokens} limbo={list(pack.limbo_ids)}"
    )
    print(pack.text)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m archive")
    p.add_argument("command", choices=["demo"])
    p.add_argument("--embedder", default="hashing")
    p.add_argument("--profile", default="small-8k")
    a = p.parse_args(argv)

    ms = MemorySystem.open(None, embedder=a.embedder, profile=a.profile)
    build(ms)
    ms.start_task(
        "Orion rover lidar kayması",
        "Lidar her açılışta kayıyor; düzelt.",
        steps=["Kalibrasyonu tekrar yap", "ROS sürümünü kontrol et"],
    )
    show("Task 1 started (Limbo preloaded)", ms)
    ms.focus("s2")
    show("Task 1, focus on step 2 (Limbo refocused)", ms)
    print("\n----- ltm_search('poster') -----")
    print(ms.tools.call("ltm_search", {"query": "poster", "k": 2}))
    ms.start_task("Prepare the science fair poster", "Lay out the poster for May.")
    show("Task 2 started (Limbo cleared and preloaded)", ms)
    print("\n----- ltm_history('lidar_cal') -----")
    print(ms.tools.call("ltm_history", {"node_id": "lidar_cal"}))
    ms.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
