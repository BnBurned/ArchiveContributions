# Install

**vB7 has been tried only on macOS, on Apple silicon (arm64).** The Linux, Windows, NVIDIA GPU and Intel Mac steps are the expected route that the code should support; they have not been tried.

## Requirements

- Python 3.11 or newer
- No graphics card is needed; the 8 bit model runs on the CPU
- Internet for the Python packages at the first install
- [Rust](https://rustup.rs), if you will build the compiled part yourself

## What is in the package?

| Part | Description |
|---|---|
| `archive/` | The Python code of the library |
| `models/gemma-8/` | 8 bit EmbeddingGemma; no download needed |
| `archive/bin/darwin-arm64/` | Ready-compiled part; only for macOS arm64 |
| `rust/` | The source of the compiled part |
| `docs/`, `README.md`, `example.py`, `LICENSE` | Documents, example and licence |
| `tests/`, `evals/` | Tests and benchmark code |

Run the commands in the package folder, where these folders are. Do not leave out the `-e` in the `pip install` command: without it, the code is copied to another place, and `models/` and the compiled part are left behind.

## macOS

1. Check your Python version (`python3 --version`). If it is old, update it from [python.org](https://www.python.org/downloads/).
2. In the package folder, create a virtual environment:

```bash
python3 -m venv env
source env/bin/activate
pip install -e ".[embed]"
```

3. Try it:

```bash
python example.py
python -m archive.native
```

The second command tells whether the compiled part is being used. On an Intel Mac there is no ready-made binary; you need to [build it](#compiled-part) yourself, but it also works without building.

If you downloaded the zip file with a browser, macOS may refuse to load the ready-made binary (it is not signed by a registered developer). In that case vB7 does the work in Python, and the results are the same. `python -m archive.native` shows which one is used. The solution is to build the binary yourself: `python -m archive.native build`. This case has not been tried.

## Linux

Not tried.

1. Install Python 3.11+ and the `venv` module with your distribution's package manager.
2. Follow steps 2 and 3 of the macOS section exactly.
3. There is no ready-made binary for Linux. To build with Rust:

```bash
python -m archive.native build
```

If you do not build it, Python does the same work.

## Windows

Not tried. In PowerShell, in the package folder:

```powershell
py -3 -m venv env
env\Scripts\Activate.ps1
pip install -e ".[embed]"
python example.py
python -m archive.native
```

If PowerShell does not allow scripts to run, use the path `env\Scripts\python.exe` without activating the environment. For the compiled part, install Rust (the Rust installation also needs the Microsoft C++ build tools), then run `python -m archive.native build`.

The environment variable is given as `$env:ARCHIVE_NATIVE = "0"` in PowerShell, and as `export ARCHIVE_NATIVE=0` on macOS and Linux.

## Additional install options

| Install | Contents |
|---|---|
| `pip install -e .` | Core only. Gemma does not work; only `hashing`, which is for tests, works |
| `pip install -e ".[embed]"` | The libraries needed for Gemma and the reranker |
| `pip install -e ".[embed,mlx]"` | Gemma on the Mac GPU (only on Macs with Apple silicon) |
| `pip install -e ".[files]"` | File support |
| `pip install -e ".[gpu]"` | NVIDIA GPU (Linux, Windows). Installed **instead of** `embed`; not installed together with `files`. Not tried |
| `pip install -e ".[quantize]"` | To produce the 8 bit model yourself |
| `pip install -e ".[dev,embed]"` | Test and code checking tools |

## Installing from a git repository

`models/` and `archive/bin/` are not kept in the git repository. If you got it with `git clone`, produce the model yourself: download the 32 bit model and convert it to 8 bit. With the virtual environment active:

```bash
pip install -e ".[embed,quantize]"
python -m archive.models download gemma
python -m archive.models quantize gemma
```

The download shows its size, source and licence and asks for confirmation. The produced folder is written to the [models folder](#models-folder). If you will not use the 32 bit model, you can then delete the source with `python -m archive.models remove gemma`. If you want the compiled part, run `python -m archive.native build`.

## Compiled part

Some stages of search (candidate scoring and ranking for a memory in a file) are written in Rust. The results are the same whether or not the compiled part is present; only the speed changes. A memory opened without a file (`Archive.open(None)`), that exists only in RAM, uses Python at this stage. Python also runs when `prf` is on and when `date_search` limits to a period.

| Command | What it does |
|---|---|
| `python -m archive.native` | Says whether the compiled part is being used |
| `python -m archive.native build` | Builds for this computer (needs Rust and the `rust/` folder) |
| `ARCHIVE_NATIVE=0` | Environment variable; turns off the compiled part |

On the first build, Rust libraries are downloaded from the internet. For another system or version, no compiled binary is loaded; the Python path is used. A part you compiled for vB6 is not used in vB7; build it again.

## Models

Nothing is downloaded when the memory is opened. If a model is missing, the error message writes the command needed.

```bash
python -m archive.models list
```

| Name | What for | How it comes | Licence |
|---|---|---|---|
| `gemma-8` | Default embedding model | With the package | Gemma terms |
| `gemma` | The 32 bit model, optional; also the source for producing `gemma-8` | `download gemma` | Gemma terms |
| `tinybert-l2` | The smallest reranker | `download tinybert-l2` | Apache-2.0 |
| `minilm` | Small reranker | `download minilm` | Apache-2.0 |
| `bge-reranker-base` | Large reranker | `download bge-reranker-base` | Not stated in the repository |

Write `python -m archive.models` at the start of the download commands. To give confirmation inside a script, add `--yes`; for Gemma, `--accept-license` is also needed.

### When is the 32 bit model needed?

Only if you will use `gemma_bits = 32`, or if you will open a file written with 32 bit without converting it:

```bash
python -m archive.models download gemma
```

It is a large download; the command shows the size and licence and asks for confirmation. See [Usage](USAGE.md#precision-8-or-32-bit).

### Gemma licence

Gemma is subject to the terms at [gemma.ai/resources/terms](https://gemma.ai/resources/terms) and the [prohibited use policy](https://gemma.ai/resources/prohibited-use/). The model folder in the package contains `NOTICE.txt` (information that the model has been modified), `GEMMA_TERMS.txt` and `GEMMA_PROHIBITED_USE_POLICY.txt`. If you give the model to someone else, give these files with it too, and read the terms.

The date words in `archive/date_data.json.gz` are not a model. They come from the Unicode CLDR, under the [Unicode License v3](../archive/licenses/UNICODE_LICENSE.txt); if you give the package to someone else, keep that file with it.

### Models folder

Downloaded and produced models are written into `.cache/archive-models` in your user folder; this is changed with `ARCHIVE_MODELS_DIR`. The 8 bit model is searched for in this order: `ARCHIVE_MODEL_GEMMA_8_DIR`, the models folder, the `models/` folder in the package.

| Command | What it does |
|---|---|
| `python -m archive.models status --verify` | Shows where the models are, checks the files |
| `python -m archive.models path gemma-8` | Writes the folder of the model |
| `python -m archive.models remove gemma` | Deletes the downloaded model after asking for confirmation |

## Mac GPU (MLX)

Only for Macs with Apple silicon, and optional. With the virtual environment active:

```bash
pip install -e ".[embed,mlx]"
```

A separate model is not downloaded, and no converted copy is made. When it is used is explained on the [Usage](USAGE.md#mac-gpu-mlx) page.

## File support

```bash
pip install -e ".[files]"
```

Models are needed only for the types you will use. PDF, Word, TXT, MD and music do not need a model.

| Type | Command | Licence |
|---|---|---|
| Text in pictures | `python -m archive.models download --files ocr` | Apache-2.0 |
| Audio | `python -m archive.models download --files audio` | Apache-2.0 |
| Photo | `python -m archive.models download --files photo` | MIT |

For audio and video formats other than WAV, `ffmpeg` must be on the computer; on macOS the `afconvert` tool, which comes ready, is also used.

## Device without internet

1. The 8 bit model is inside the package; no extra model is needed. Download the reranker and file models on a computer with internet. If the processor family is different, add `--all-platforms`.
2. Copy the package folder and the model folder to the target device, and show the location with `ARCHIVE_MODELS_DIR`.
3. Prepare the Python packages in advance to suit the target device.
