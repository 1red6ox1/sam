#!/usr/bin/env python3
"""Build a standalone WASM HTML presentation in docs/index.html for GitHub Pages."""

from __future__ import annotations

import ast
import base64
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zlib

import numpy as np


REPO_DIR = Path(__file__).resolve().parent
BUILD_DIR = Path("/tmp/sam_wasm_build")
DOCS_DIR = REPO_DIR / "docs"
OUT_HTML = DOCS_DIR / "index.html"
MARIMO_BIN = REPO_DIR / ".venv" / "bin" / "marimo"

TARGET_ASSETS = [
    "spoken_target.aiff",
    "spoken_target_masking.aiff",
    "spoken_target_speech.aiff",
]
NOISE_ASSETS = [
    "NOISEX92/babble/signal.wav",
    "NOISEX92/factory1/signal.wav",
    "NOISEX92/destroyerengine/signal.wav",
    "NOISEX92/destroyerops/signal.wav",
]
NOISE_TRIM_SEC = 2.0
FS = 16000


def _find_asset(rel_path: str, search_roots: list[Path]) -> Path:
    for root in search_roots:
        candidate = root / rel_path
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Required audio asset '{rel_path}' not found in {[str(r) for r in search_roots]}"
    )


def _encode_audio_assets() -> dict[str, str]:
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))
    import speech_separation_engine as sse

    search_roots = [
        REPO_DIR,
        REPO_DIR.parent,
        REPO_DIR.parent / "speech_separation_py",
    ]
    encoded: dict[str, str] = {}

    for rel in TARGET_ASSETS:
        path = _find_asset(rel, search_roots)
        sig = sse.local_read_mono(path, FS)
        pcm = np.round(np.clip(sig, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        encoded[rel] = base64.b64encode(zlib.compress(pcm, 9)).decode("ascii")

    max_noise_samples = int(round(NOISE_TRIM_SEC * FS))
    for rel in NOISE_ASSETS:
        path = _find_asset(rel, search_roots)
        sig = sse.local_read_mono(path, FS)[:max_noise_samples]
        pcm = np.round(np.clip(sig, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        encoded[rel] = base64.b64encode(zlib.compress(pcm, 9)).decode("ascii")

    return encoded


def _verify_standalone_ast(code: str) -> None:
    if "# /// script" in code:
        raise RuntimeError("Standalone notebook must not contain a PEP 723 '# /// script' header.")
    tree = ast.parse(code)
    forbidden = {"speech_separation_engine", "sounddevice", "soundfile"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in forbidden:
                    raise RuntimeError(f"Forbidden import in WASM notebook: {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            if root in forbidden:
                raise RuntimeError(f"Forbidden import-from in WASM notebook: {node.module}")


def build() -> None:
    engine_path = REPO_DIR / "speech_separation_engine.py"
    slides_path = REPO_DIR / "present_speech_separation_slides.py"
    layout_path = REPO_DIR / "layouts" / "present_speech_separation_slides.slides.json"

    engine_src_bytes = engine_path.read_text(encoding="utf-8").encode("utf-8")
    engine_b64 = base64.b64encode(zlib.compress(engine_src_bytes, 9)).decode("ascii")
    audio_b64_map = _encode_audio_assets()
    audio_json = json.dumps(audio_b64_map, separators=(",", ":"))

    slides_src = slides_path.read_text(encoding="utf-8")
    target_pattern = re.compile(
        r"""    import marimo as mo\n    import numpy as np\n\n    _here = Path\(__file__\)\.resolve\(\)\.parent\n    if str\(_here\) not in sys\.path:\n        sys\.path\.insert\(0, str\(_here\)\)\n\n    import speech_separation_engine as sse\n\n    engine = sse\.SpeechSeparationEngine\(enable_audio=(?:True|False)\)"""
    )

    replacement_block = f"""    import types
    import zlib

    import marimo as mo
    import matplotlib
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap
    from matplotlib.figure import Figure
    import numpy as np

    _ENGINE_SRC_ZLIB_B64 = {engine_b64!r}
    _EMBEDDED_AUDIO_ZLIB_B64 = {audio_json}

    _engine_src = zlib.decompress(base64.b64decode(_ENGINE_SRC_ZLIB_B64)).decode("utf-8")
    sse = types.ModuleType("speech_separation_engine")
    sse.__file__ = "/speech_separation_engine.py"
    sys.modules["speech_separation_engine"] = sse
    exec(_engine_src, sse.__dict__)

    _embedded_audio = {{
        _k: np.frombuffer(zlib.decompress(base64.b64decode(_v)), dtype="<i2").astype(np.float64) / 32767.0
        for _k, _v in _EMBEDDED_AUDIO_ZLIB_B64.items()
    }}
    engine = sse.SpeechSeparationEngine(enable_audio=False, embedded_assets=_embedded_audio)"""

    standalone_src, count = target_pattern.subn(
        lambda _: replacement_block, slides_src, count=1
    )
    if count != 1:
        raise RuntimeError(
            "Expected import/engine block not found in present_speech_separation_slides.py"
        )
    _verify_standalone_ast(standalone_src)

    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
    (BUILD_DIR / "layouts").mkdir(parents=True, exist_ok=True)
    standalone_slides = BUILD_DIR / "present_speech_separation_slides.py"
    standalone_slides.write_text(standalone_src, encoding="utf-8")
    shutil.copy2(layout_path, BUILD_DIR / "layouts" / layout_path.name)

    marimo_cmd = str(MARIMO_BIN) if MARIMO_BIN.exists() else "marimo"
    subprocess.run([marimo_cmd, "check", str(standalone_slides)], check=True)

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            marimo_cmd,
            "export",
            "html-wasm",
            "--mode",
            "run",
            "--no-show-code",
            "--single-file",
            "--execute",
            "--no-sandbox",
            "-f",
            "-o",
            str(OUT_HTML),
            str(standalone_slides),
        ],
        check=True,
    )
    (DOCS_DIR / ".nojekyll").touch()

    if not OUT_HTML.is_file() or OUT_HTML.stat().st_size == 0:
        raise RuntimeError(f"Exported HTML missing or empty: {OUT_HTML}")

    html_text = OUT_HTML.read_text(encoding="utf-8")
    if "<marimo-wasm" not in html_text:
        raise RuntimeError("Exported HTML does not contain <marimo-wasm tag.")
    if "slides" not in html_text:
        raise RuntimeError("Exported HTML does not appear to include slides layout metadata.")

    size_mb = OUT_HTML.stat().st_size / (1024.0 * 1024.0)
    print(f"Built {OUT_HTML} ({size_mb:.2f} MB) with {len(audio_b64_map)} embedded audio assets.")


if __name__ == "__main__":
    build()
