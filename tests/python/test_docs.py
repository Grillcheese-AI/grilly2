"""The documentation's code runs, and the API reference matches the code.

- Every ```python block in README.md, docs/getting-started.md and
  docs/api.md runs, in order, one fresh interpreter per file, so a guide's
  later blocks can use what its earlier ones defined. A block directly
  under an HTML comment that starts ``<!-- not run:`` is skipped, and the
  comment says why (a model download, say). A failure's traceback names
  the markdown file and its line.
- Every script in examples/ runs in a fresh interpreter. Those that need a
  model in the Hugging Face cache, or PyAV, are skipped without them.
- docs/api.md is checked against the code both ways: every ``grilly.…``
  name written in it must exist, and every public name of the torch-shaped
  modules must appear in it, so an op added without documentation fails
  here.

Blocks and examples run out of process because two of them install
``grilly.torch_alias``, which replaces ``torch`` in ``sys.modules`` and
would break every test after it that compares against real torch.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import grilly

ROOT = Path(__file__).resolve().parents[2]
DOCS = ["README.md", "docs/getting-started.md", "docs/api.md"]
EXAMPLES = sorted(p.name for p in (ROOT / "examples").glob("*.py"))
TIMEOUT = 600

# runs the blocks it is given in one namespace; each is padded with blank
# lines so a traceback's line number is the markdown file's
_RUNNER = """
import json, sys
ns = {"__name__": "__main__"}
for block in json.load(open(sys.argv[1], encoding="utf-8")):
    code = "\\n" * (block["line"] - 1) + block["code"]
    exec(compile(code, block["file"], "exec"), ns)
"""


def python_blocks(relpath: str) -> list[dict]:
    """The runnable ```python blocks of a markdown file, with the line each
    one's code starts on."""
    lines = (ROOT / relpath).read_text(encoding="utf-8").splitlines()
    blocks, i = [], 0
    while i < len(lines):
        if lines[i].strip() == "```python":
            start = i + 1
            end = next(j for j in range(start, len(lines)) if lines[j].strip() == "```")
            above = next((lines[j].strip() for j in range(i - 1, -1, -1) if lines[j].strip()), "")
            if not above.startswith("<!-- not run:"):
                code = textwrap.dedent("\n".join(lines[start:end]))
                blocks.append({"file": relpath, "line": start + 1, "code": code + "\n"})
            i = end
        i += 1
    return blocks


def run(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, *args], cwd=cwd, env=env, capture_output=True,
                          text=True, encoding="utf-8", timeout=TIMEOUT)


@pytest.mark.parametrize("doc", DOCS)
def test_the_python_blocks_in_the_docs_run(doc, tmp_path):
    blocks = python_blocks(doc)
    assert blocks, f"{doc} has no runnable python blocks; was the fence syntax changed?"
    (tmp_path / "blocks.json").write_text(json.dumps(blocks), encoding="utf-8")
    (tmp_path / "runner.py").write_text(_RUNNER, encoding="utf-8")
    done = run([str(tmp_path / "runner.py"), str(tmp_path / "blocks.json")], cwd=tmp_path)
    assert done.returncode == 0, f"a block in {doc} failed:\n{done.stdout}\n{done.stderr}"


def _have(*modules: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in modules)


def _qwen_cached() -> bool:
    if not _have("huggingface_hub", "tokenizers", "jinja2"):
        return False
    from huggingface_hub import try_to_load_from_cache
    files = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")
    return all(isinstance(try_to_load_from_cache("Qwen/Qwen2.5-0.5B-Instruct", f), str) for f in files)


# what an example needs beyond grilly itself, and how to tell it is there
NEEDS = {
    "generate_text.py": ("Qwen2.5-0.5B-Instruct in the Hugging Face cache", _qwen_cached),
    "generate_without_huggingface.py": ("Qwen2.5-0.5B-Instruct in the Hugging Face cache", _qwen_cached),
    "video_frame_generation.py": ("PyAV (pip install av)", lambda: _have("av")),
}


@pytest.mark.parametrize("name", EXAMPLES)
def test_the_examples_run(name, tmp_path):
    if name in NEEDS and not NEEDS[name][1]():
        pytest.skip(f"needs {NEEDS[name][0]}")
    done = run([str(ROOT / "examples" / name)], cwd=tmp_path)
    assert done.returncode == 0, f"examples/{name} failed:\n{done.stdout}\n{done.stderr}"


def _code_spans(relpath: str) -> list[str]:
    text = (ROOT / relpath).read_text(encoding="utf-8")
    text = re.sub(r"```.*?```", "", text, flags=re.S)       # fenced blocks run above
    return re.findall(r"`([^`]+)`", text)


def _resolve(dotted: str):
    """``grilly.a.b.c`` as an object: the longest importable module prefix,
    then attributes."""
    parts = dotted.split(".")
    for n in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:n]))
        except ImportError:
            continue
        for attr in parts[n:]:
            obj = getattr(obj, attr)
        return obj
    raise ImportError(dotted)


def test_every_grilly_name_in_the_docs_exists():
    names = sorted({m.group(0) for doc in DOCS for span in _code_spans(doc)
                    for m in [re.match(r"grilly(\.[A-Za-z_]\w*)+", span)] if m})
    assert len(names) > 30, names       # the docs name 43 today; a guard against matching nothing
    missing = []
    for name in names:
        try:
            _resolve(name)
        except (ImportError, AttributeError) as exc:
            missing.append(f"{name} ({type(exc).__name__}: {exc})")
    assert not missing, "the docs name things grilly does not have:\n" + "\n".join(missing)


def _public(module_name: str) -> set[str]:
    module = importlib.import_module(module_name)
    names = getattr(module, "__all__", None) or [n for n in dir(module) if not n.startswith("_")]
    out = set()
    for n in names:
        obj = getattr(module, n, None)
        if obj is None or (type(obj).__name__ == "module"):
            continue        # a name in __all__ that does not resolve is not this test's to report
        out.add(n)
    return out


# the modules whose whole public surface docs/api.md must list
TORCH_SHAPED = ["grilly", "grilly.nn", "grilly.nn.functional", "grilly.nn.init", "grilly.nn.utils",
                "grilly.optim", "grilly.utils.checkpoint", "grilly.cuda", "grilly.compiler",
                "grilly.autograd", "grilly.random"]


def test_every_public_name_is_in_the_api_reference():
    words = {w for span in _code_spans("docs/api.md") for w in re.findall(r"[A-Za-z_]\w*", span)}
    undocumented = {}
    for module_name in TORCH_SHAPED:
        gap = sorted(_public(module_name) - words)
        if gap:
            undocumented[module_name] = gap
    gap = sorted({n for n in dir(grilly.Tensor) if not n.startswith("_")} - words)
    if gap:
        undocumented["grilly.Tensor"] = gap
    assert not undocumented, ("public names missing from docs/api.md (add them, or say they "
                              "are not implemented):\n" + json.dumps(undocumented, indent=1))
