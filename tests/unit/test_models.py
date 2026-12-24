"""archive.models: catalogue, downloader (local HTTP server and fixtures only; no real network),
corrupted and interrupted downloads, licence confirmation, remove, lookup order."""
import contextlib
import hashlib
import http.server
import io
import os
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_small_models import env  # noqa: E402
from test_vb3_aio import raises  # noqa: E402

from archive import modelhome as mh, models as M  # noqa: E402
from archive.errors import ConfigError  # noqa: E402

REPO, REV = "acme/fake-model", "a" * 40
GOOD = {"model.bin": b"0123456789" * 5000, "config.json": b'{"a": 1}\n'}


def _git_sha1(b):
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def _fake(name="fake", lic="mit", files=GOOD, tamper=None):
    fs = []
    for path, data in files.items():
        if path.endswith(".json"):
            fs.append(M.File(path, len(data), "git-sha1", _git_sha1(data)))
        else:
            fs.append(M.File(path, len(data), "sha256", hashlib.sha256(data).hexdigest()))
    return M.Model(name, REPO, REV, lic, tuple(fs))


class Server:
    """Serves /<repo>/resolve/<rev>/<path> from a dict; `mode` changes what it sends."""

    def __init__(self, files, mode="ok"):
        outer = self
        self.files, self.mode, self.hits = files, mode, []

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                outer.hits.append(self.path)
                rel = self.path.split(f"/{REPO}/resolve/{REV}/", 1)[-1]
                data = outer.files.get(rel)
                if data is None:
                    self.send_error(404)
                    return
                if outer.mode == "corrupt":
                    data = b"X" * len(data)
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if outer.mode == "cut":
                    self.wfile.write(data[: len(data) // 2])
                    self.wfile.flush()
                    self.connection.close()
                    return
                self.wfile.write(data)

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()


class sandbox:
    """Models directory in a temp dir, a fake catalogue entry, a local server."""

    def __init__(self, mode="ok", lic="mit"):
        self.mode, self.lic = mode, lic

    def __enter__(self):
        self.tmp = tempfile.mkdtemp()
        self.server = Server(GOOD, self.mode)
        self.model = _fake(lic=self.lic)
        M.CATALOGUE["fake"] = self.model
        self.env = env(ARCHIVE_MODELS_DIR=self.tmp, ARCHIVE_MODELS_BASE_URL=self.server.url, ARCHIVE_MODEL_FAKE_DIR=None)
        self.env.__enter__()
        return self

    def __exit__(self, *a):
        self.env.__exit__()
        self.server.close()
        M.CATALOGUE.pop("fake", None)

    @property
    def dir(self):
        return Path(self.tmp) / "fake"


def quiet(*a, **k):
    pass


def test_catalogue_pins_match_the_repository_revisions_and_licences():
    assert set(M.CATALOGUE) == set(mh.REPOS)
    for n, m in M.CATALOGUE.items():
        assert (m.repo, m.revision) == mh.REPOS[n] and len(m.revision) == 40
        assert all(f.algo in ("sha256", "git-sha1") and len(f.digest) in (64, 40) for f in m.files)
    assert M.CATALOGUE["gemma"].needs_confirmation and not M.CATALOGUE["minilm"].needs_confirmation
    assert M.CATALOGUE["clip"].license == "mit" and M.CATALOGUE["minilm"].license == "apache-2.0"
    assert M.CATALOGUE["bge-reranker-base"].license == ""  # the repository states none
    gemma_files = {f.path for f in M.CATALOGUE["gemma"].files}
    from archive.embed import gemma as g
    assert gemma_files == set(g.FILES)


def test_catalogue_checksums_match_the_verified_local_files():
    root = Path(__file__).resolve().parents[3] / "modeller"
    pairs = {"minilm": "minilm", "tinybert-l2": "tinybert-l2", "bge-reranker-base": "bge-reranker-base",
             "paddleocr": "paddleocr", "whisper-base": "whisper-base", "clip": "clip"}
    checked = 0
    for name, folder in pairs.items():
        for f in M.CATALOGUE[name].files:
            p = root / folder / f.path
            if p.is_file():
                assert M.file_ok(p, f, deep=True), (name, f.path)
                checked += 1
    print("checked", checked)


def test_machine_picks_the_onnx_file_of_its_cpu():
    f = M.CATALOGUE["tinybert-l2"]
    names = {x.path for x in f.for_machine()}
    assert len(names) == 3 and len({x.path for x in f.for_machine(True)}) == 4


def test_download_status_path_and_second_run_is_a_no_op():
    with sandbox() as sb:
        assert M.locate("fake")[0] == "absent"
        M.download(["fake"], yes=True, out=quiet)
        assert M.locate("fake", deep=True) == ("models-dir", sb.dir)
        assert (sb.dir / "model.bin").read_bytes() == GOOD["model.bin"]
        assert not list(sb.dir.glob("*.part"))
        hits = len(sb.server.hits)
        M.download(["fake"], yes=True, out=quiet)
        assert len(sb.server.hits) == hits
        assert M.main(["path", "fake"]) == 0


def test_corrupted_download_is_deleted_and_never_valid():
    with sandbox("corrupt") as sb:
        raises(M.DownloadError, M.download, ["fake"], yes=True, out=quiet, text="checksum mismatch")
        assert not (sb.dir / "model.bin").exists() and not list(sb.dir.rglob("*.part"))
        assert M.locate("fake")[0] == "absent"


def test_interrupted_download_leaves_no_file():
    with sandbox("cut") as sb:
        try:
            M.download(["fake"], yes=True, out=quiet)
        except ConfigError as e:
            assert "incomplete" in str(e) or "network" in str(e) or "IncompleteRead" in str(e), str(e)
        else:
            raise AssertionError("no error")
        assert not (sb.dir / "model.bin").exists() and not list(sb.dir.rglob("*.part"))
        assert M.locate("fake")[0] == "absent"


def test_half_written_final_file_does_not_count():
    with sandbox() as sb:
        sb.dir.mkdir(parents=True)
        (sb.dir / "model.bin").write_bytes(GOOD["model.bin"][:100])
        (sb.dir / "config.json").write_bytes(GOOD["config.json"])
        assert M.locate("fake")[0] == "absent"
        M.download(["fake"], yes=True, out=quiet)  # replaces the wrong-size file
        assert M.locate("fake", deep=True)[0] == "models-dir"


def test_https_only():
    with env(ARCHIVE_MODELS_BASE_URL="http://example.com", ARCHIVE_MODELS_DIR=tempfile.mkdtemp()):
        raises(M.DownloadError, M._base_url, text="only https")
    with env(ARCHIVE_MODELS_BASE_URL="http://127.0.0.1:9"):
        assert M._base_url() == "http://127.0.0.1:9"
    with env(ARCHIVE_MODELS_BASE_URL=None):
        assert M._base_url().startswith("https://")


def test_gemma_style_licence_needs_its_own_confirmation():
    with sandbox(lic="gemma") as sb:
        raises(M.DownloadError, M.download, ["fake"], yes=True, out=quiet, text="licence not accepted")
        assert not sb.server.hits
        M.download(["fake"], yes=True, accept_license=True, out=quiet)
        assert M.locate("fake")[0] == "models-dir"


def test_without_yes_a_script_is_refused_and_nothing_is_fetched():
    with sandbox() as sb:
        raises(M.DownloadError, M.download, ["fake"], out=quiet, text="--yes")
        assert not sb.server.hits


def test_remove_deletes_only_catalogue_files_inside_the_models_dir():
    with sandbox() as sb:
        M.download(["fake"], yes=True, out=quiet)
        (sb.dir / "mine.txt").write_text("keep")
        outside = Path(tempfile.mkdtemp()) / "x.json"
        outside.write_text("do not delete")
        (sb.dir / "config.json").unlink()
        (sb.dir / "config.json").symlink_to(outside)  # resolves outside the models directory
        n = M.remove(["fake"], yes=True, out=quiet)
        assert n == 1 and not (sb.dir / "model.bin").exists()
        assert (sb.dir / "mine.txt").read_text() == "keep" and outside.read_text() == "do not delete"
        assert (sb.dir / "config.json").is_symlink()
        raises(ConfigError, M.remove, ["nope"], yes=True, out=quiet, text="unknown model")


def test_remove_asks_before_deleting():
    with sandbox() as sb:
        M.download(["fake"], yes=True, out=quiet)
        raises(M.DownloadError, M.remove, ["fake"], out=quiet, text="--yes")
        assert (sb.dir / "model.bin").exists()


def test_explicit_environment_directory_wins_over_the_models_directory():
    with sandbox() as sb:
        M.download(["fake"], yes=True, out=quiet)
        other = Path(tempfile.mkdtemp())
        for f in GOOD:
            (other / f).write_bytes(GOOD[f])
        with env(ARCHIVE_MODEL_FAKE_DIR=str(other)):
            assert M.locate("fake") == ("env", other)


def test_a_model_in_the_hf_cache_counts_as_present():
    with env(ARCHIVE_MODELS_DIR=tempfile.mkdtemp()):
        where, p = M.locate("minilm")
        if where == "hf-cache":
            assert p.is_dir()
        else:
            print("skip (minilm not in the HF cache)")


def test_preset_models_and_cli_without_network():
    with env(ARCHIVE_MODEL_GEMMA_8_DIR=None, ARCHIVE_MODELS_DIR=tempfile.mkdtemp()):
        real, mh.SHIPPED_DIR = mh.SHIPPED_DIR, Path(tempfile.mkdtemp())
        try:  # no 8 bit model anywhere: it is built from the 32-bit download
            assert M.preset_models("gemma") == ["gemma"] and M.preset_models("precise") == ["gemma", "minilm"]
            d = mh.SHIPPED_DIR / "gemma-8"
            for f in M.CONVERTED_FILES:
                (d / f).parent.mkdir(parents=True, exist_ok=True)
                (d / f).write_bytes(b"x")
            assert M.preset_models("gemma") == [] and M.preset_models("precise") == ["minilm"]
        finally:
            mh.SHIPPED_DIR = real
    assert M.main(["list"]) == 0 and M.main(["status"]) == 0
    real, M.download = M.download, lambda *a, **k: None  # nothing is fetched
    try:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            assert M.main(["download", "gemma"]) == 0
    finally:
        M.download = real
    assert "python -m archive.models quantize gemma 8" in out.getvalue()
    with env(ARCHIVE_MODELS_DIR=tempfile.mkdtemp(), ARCHIVE_RERANKER_TINY_DIR=None):
        assert M.main(["path", "tinybert-l2"]) in (0, 1)
