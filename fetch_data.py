"""Fetch and verify the original 28-pixel PathMNIST archive."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

URL = "https://zenodo.org/records/10519652/files/pathmnist.npz?download=1"
MD5 = "a8b06965200029087d5bd730944a56c1"
DEST = Path("data/pathmnist.npz")


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.is_file():
        with DEST.open("rb") as saved:
            if hashlib.file_digest(saved, "md5").hexdigest() == MD5:
                print(f"Verified {DEST}")
                return

    request = Request(URL, headers={"User-Agent": "CBIO7501-PathMNIST/0.1"})
    with NamedTemporaryFile(dir=DEST.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        digest = hashlib.md5()
        with urlopen(request, timeout=120) as response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != MD5:
            raise ValueError("Unexpected PathMNIST checksum. Please retry the download.")
        os.replace(temporary, DEST)
        print(f"Downloaded and verified {DEST}")
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
