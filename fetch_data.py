"""Fetch and verify the Keras MNIST handwritten digit archive."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
DEST = Path("data/mnist.npz")


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.is_file():
        with DEST.open("rb") as saved:
            if hashlib.file_digest(saved, "sha256").hexdigest() == SHA256:
                print(f"Verified {DEST}")
                return

    request = Request(URL, headers={"User-Agent": "CBIO7501-MNIST/0.1"})
    with NamedTemporaryFile(dir=DEST.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        digest = hashlib.sha256()
        with urlopen(request, timeout=120) as response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != SHA256:
            raise ValueError("Unexpected MNIST checksum. Please retry the download.")
        os.replace(temporary, DEST)
        print(f"Downloaded and verified {DEST}")
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
