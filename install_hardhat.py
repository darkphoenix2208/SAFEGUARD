"""Install the pinned YOLO11s bare-head ONNX checkpoint for a camera profile."""
import argparse
import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

URL = ("https://huggingface.co/nduka1999/nd_ppe_yolo11s/resolve/"
       "90f3e8915ef403dbbc77bb6ba713916321e2970f/best.onnx")
SHA256 = "f3d600afc077aac988a25f6f51a04f80a81857fa30943fc91fb11eebc0afe1e4"
FALLBACK_URL = ("https://huggingface.co/mancalazure/construction-ppe-safety/resolve/"
                "70cc801710f246765f70ada7248d9560ec749bb2/best.onnx")
FALLBACK_SHA256 = "1d5f3cf69883e89ba6e2b3836a0b21623044e9a682f1f00dfbacac97b99baf94"


def install(destination, url=URL, checksum=SHA256):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        with destination.open("rb") as existing:
            if hashlib.file_digest(existing, "sha256").hexdigest() == checksum:
                return
        raise FileExistsError(f"A different file already exists at {destination}")
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        with urlopen(url, timeout=60) as source, temporary.open("wb") as output:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != checksum:
            raise ValueError("Checkpoint checksum mismatch")
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", nargs="?", type=Path)
    parser.add_argument("--fallback", action="store_true", help="Install the secondary hard-hat checkpoint")
    args = parser.parse_args()
    if args.fallback:
        install(args.destination or "weights/hardhat-fallback.onnx", FALLBACK_URL, FALLBACK_SHA256)
    else:
        install(args.destination or "weights/nd-ppe-yolo11s.onnx")
