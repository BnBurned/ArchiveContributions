# Auto-selection

Auto-selection is experimental and is off at first. It makes two separate decisions:

| Decision | When | What it looks at |
|---|---|---|
| Which preset will a new memory be opened with? | When a new memory is opened, once | RAM, time limit, the models on the machine, bans |
| Which preset for this question? | For every question | The words of the question, the window, the number of speakers, resources, bans |

```python
from archive.vb7 import Archive

mem = Archive.open(
    "auto.sqlite3",
    config="auto",
    autopreset="rules",
    autopreset_ban=["precise"],
    max_ram_mb=4000,
)
mem.add_session("2023-05-08", [("Ada", "I finally adopted a cat yesterday!")])
print(mem.recall("When did Ada adopt the cat?"))
print(mem.picked)        # the setting chosen at open, the reason and the eliminated ones
print(mem.last_route())  # the setting chosen for the last question, the reason and the eliminated ones
```

When `autopreset = "off"` (the default), none of these run.

## When a new memory is opened

If `config="auto"` is given, or `autopreset` is on and no preset is named, the choice is made before the model is loaded. The order is `gemma`, then `compact`, then the other allowed presets. The first setting that is not banned, whose model is on the machine, and that fits the limits is used. The index of an existing file does not change: `gemma_bits` and `vector_size` are taken from the file, and the choice does not touch them. For `gemma_bits = 32`, the 32 bit model must be on the machine.

## For every question

1. Banned settings, and those not on the allow list, are removed.
2. Those whose model is not on the machine are removed. Nothing is downloaded.
3. Those exceeding the RAM or time limit are removed.
4. Those that do not match the memory's index are removed.
5. From the rest, the rules choose. If no rule applies, the memory's own setting is used; if that has been eliminated too, the cheapest allowed setting is used.

| Rule | Condition | Preference |
|---|---|---|
| Time, large window | Words such as "when", "how long", "before" and a window of at least 16k | `temporal`, then `compact` |
| Time | The same words, smaller window | `compact`, then `max_recall`; if the memory already resolves dates, its own setting stays |
| Large window | At least 16k | `max_recall_16k` |
| Inference | Words such as "would", "likely", "why did" | `inference` |
| Group | More than two speakers | `group_chat` |

The rules recognise English words. In another language only date words count, as a time question; without them the time and inference rules do not apply. The window and speaker rules work in every language. Settings that you give by hand stay above the chosen preset. The choice applies only to that question; `mem.settings()` does not change. The rules are not a quality guarantee.

## Banning and limiting

```toml
autopreset = "rules"
autopreset_ban = ["precise"]
autopreset_allow = []
max_ram_mb = 4000
```

- **A ban is absolute.** A banned setting is not used as a fallback either.
- A ban applies to the preset name. Since all presets use the same model, you cannot keep the model out with bans.
- `max_ram_mb` chooses according to the known measurements; it does not set a limit at the operating system level. If you give a value below the RAM needed, `open` raises an error.
- On a system where free RAM cannot be read, settings that need a large model are not chosen unless `max_ram_mb` is given.

## Measuring resources

The package has reference values taken on another computer. Measure on your own device (it takes a little while; the result is written to the model folder):

```bash
python -m archive.autopreset calibrate
```

To see the status and try a question:

```bash
python -m archive.autopreset status --max-ram-mb 4000
```

```bash
python -m archive.autopreset explain "When did Ada adopt the cat?" --window 16384
```

## Errors

| Message | Meaning |
|---|---|
| `no suitable preset for a new memory` | Bans and limits eliminated all settings; the message gives the reason for each one |
| `no preset is usable` | The same situation, for an existing memory |
| `unknown preset(s)` | A name in the ban or allow list that is not known |
| `autopreset 'cascade' no longer exists in vB7` | An old setting; write `"rules"` or `"off"` |

## Limits

- Time values are averages, not guarantees. Do not put them in a real-time control loop.
- The rules recognise the words of a question, not its meaning, and can be wrong. Check with `last_route()`.
