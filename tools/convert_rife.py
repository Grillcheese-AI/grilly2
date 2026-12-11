"""Fetch RIFE v4.26 and convert its weights to safetensors for grilly.video.

    python tools/convert_rife.py                 # into grilly's cache
    python tools/convert_rife.py --out rife.safetensors

The authors publish the checkpoint as ``RIFEv4.26_0921.zip`` in the Hugging
Face repository ``hzwer/RIFE`` (MIT, https://github.com/hzwer/Practical-RIFE).
Inside is ``flownet.pkl``, a torch pickle. This script reads it with
``torch.load(weights_only=True)``, which accepts tensors and plain
containers only, so nothing in the file can run code, and writes the same
tensors as safetensors. Nothing else in the archive is used.

Needs torch (CPU is enough), safetensors and huggingface_hub, once.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import zipfile

REPO, ARCHIVE, MEMBER = "hzwer/RIFE", "RIFEv4.26_0921.zip", "RIFEv4.26_0921/flownet.pkl"
#: sha256 of the archive this was written against; a different file is refused
ARCHIVE_SHA256 = "1fa9b9cda3d9b8c3e301359e2595960902f97bf926c08598b0e9957a3f3f760e"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--archive", help=f"a local copy of {ARCHIVE} (default: download it)")
    p.add_argument("--out", help="output file (default: grilly.video.rife.default_weights())")
    a = p.parse_args()

    import torch
    from safetensors.torch import save_file

    archive = a.archive
    if archive is None:
        from huggingface_hub import hf_hub_download
        archive = hf_hub_download(REPO, ARCHIVE)
    with open(archive, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != ARCHIVE_SHA256:
        raise SystemExit(f"{archive}: sha256 {digest} is not the archive this script expects ({ARCHIVE_SHA256})")
    with zipfile.ZipFile(archive) as z:
        raw = z.read(MEMBER)
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    tensors = {}
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            raise SystemExit(f"{name}: expected a tensor, found {type(value).__name__}")
        tensors[name.removeprefix("module.")] = value.contiguous()

    out = a.out
    if out is None:
        from grilly.video import rife
        out = str(rife.default_weights())
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    save_file(tensors, out, metadata={"model": "RIFE v4.26", "source": f"{REPO}/{ARCHIVE}", "license": "MIT"})
    print(f"wrote {out}: {len(tensors)} tensors, {sum(v.numel() for v in tensors.values())} parameters")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
