"""Settings, presets and values that vB7 no longer has: refused by name, never ignored."""

import pytest

from archive import vb3_aio as A


@pytest.mark.parametrize("key", A.REMOVED_KEYS)
def test_a_removed_setting_is_named(tmp_path, key):
    toml = tmp_path / "a.toml"
    toml.write_text(f"{key} = 1\n", encoding="utf-8")
    for given in ({key: 1}, str(toml)):
        with pytest.raises(A.SettingError, match=rf"no longer exist in vB7, delete them: {key}"):
            A.resolve(given)
    mem = A.AIOMemory.open(None, embedder="hashing")
    with pytest.raises(A.SettingError, match=key):
        mem.set(**{key: 1})
    mem.close()


def test_several_removed_settings_are_named_at_once(tmp_path):
    with pytest.raises(A.SettingError, match="base, word_score, potion_loader"):
        A.resolve({"base": "vB3", "word_score": True, "potion_loader": "lean", "prf": True})


@pytest.mark.parametrize("name", A.REMOVED_PRESETS)
def test_a_removed_preset_is_named(name):
    for given in (name, {"preset": name}):
        with pytest.raises(A.SettingError, match=f"preset '{name}' no longer exists"):
            A.resolve(given)


@pytest.mark.parametrize("name", A.REMOVED_EMBEDDERS)
def test_a_removed_embedder_is_named(name):
    with pytest.raises(A.SettingError, match=f"embedder '{name}' no longer exists"):
        A.resolve({"embedder": name})


def test_cascade_is_named():
    with pytest.raises(A.SettingError, match="cascade' no longer exists"):
        A.resolve({"autopreset": "cascade"})
