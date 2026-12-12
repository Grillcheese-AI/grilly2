"""Fetch RIFE v4.26's weights for grilly.video and grilly-live.

    python tools/fetch_rife.py                  # into grilly's cache
    python tools/fetch_rife.py --out rife.safetensors
    python tools/fetch_rife.py --source authors  # from the authors' archive

Two sources, holding the same numbers bit for bit (checked tensor by
tensor when this was written):

- ``comfy-org`` (the default): ``rife_v4.26.safetensors`` in the Hugging
  Face repository ``Comfy-Org/Frame-Interpolation``. Already safetensors,
  inference weights only. Needs only ``huggingface_hub``: the file is
  downloaded, its sha256 checked, and copied.
- ``authors``: ``RIFEv4.26_0921.zip`` in ``hzwer/RIFE``, the authors' own
  release (MIT, https://github.com/hzwer/Practical-RIFE). Inside is
  ``flownet.pkl``, a torch pickle, read here with
  ``torch.load(weights_only=True)``, which accepts tensors and plain
  containers only, so nothing in the file can run code. Needs torch (CPU
  is enough) and safetensors.

The two name the network's blocks differently (``blocks.0.`` and
``block0.``); grilly reads both.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import shutil
import zipfile

#: (repository, file, sha256 of the file this was written against)
COMFY = ("Comfy-Org/Frame-Interpolation", "frame_interpolation/rife_v4.26.safetensors",
         "151874592c877740e5db11522f4514df569eeafb0a0fcb2696f16e9e8d317c94")
AUTHORS = ("hzwer/RIFE", "RIFEv4.26_0921.zip",
           "1fa9b9cda3d9b8c3e301359e2595960902f97bf926c08598b0e9957a3f3f760e")
PICKLE = "RIFEv4.26_0921/flownet.pkl"


def checked(path: str, expected: str) -> str:
    """``path``, if its sha256 is the one this script was written against."""
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != expected:
        raise SystemExit(f"{path}: sha256 {digest} is not the file this script expects ({expected})")
    return path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--source", choices=["comfy-org", "authors"], default="comfy-org",
                   help="where the weights come from (default comfy-org: safetensors, no torch needed)")
    p.add_argument("--file", help="a local copy of the source's file (default: download it)")
    p.add_argument("--out", help="output file (default: grilly.video.rife.default_weights())")
    a = p.parse_args()

    repo, name, sha256 = COMFY if a.source == "comfy-org" else AUTHORS
    path = a.file
    if path is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo, name)
    checked(path, sha256)

    out = a.out
    if out is None:
        from grilly.video import rife
        out = str(rife.default_weights())
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    if a.source == "comfy-org":
        shutil.copyfile(path, out)
        print(f"wrote {out} (from {repo}/{name})")
        return 0

    import torch
    from safetensors.torch import save_file

    with zipfile.ZipFile(path) as z:
        raw = z.read(PICKLE)
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    tensors = {}
    for key, value in state.items():
        if not isinstance(value, torch.Tensor):
            raise SystemExit(f"{key}: expected a tensor, found {type(value).__name__}")
        tensors[key.removeprefix("module.")] = value.contiguous()
    save_file(tensors, out, metadata={"model": "RIFE v4.26", "source": f"{repo}/{name}", "license": "MIT"})
    print(f"wrote {out}: {len(tensors)} tensors, {sum(v.numel() for v in tensors.values())} parameters")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
