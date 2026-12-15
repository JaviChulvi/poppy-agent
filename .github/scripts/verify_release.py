"""Verify that an index serves the exact wheel and sdist selected for publication."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen


def verify(host, directory):
    wheel, = directory.glob("*.whl")
    sdist, = directory.glob("*.tar.gz")
    name, version, *_ = wheel.name.split("-")
    # The publisher can write a Sigstore attestation alongside each archive.
    allowed = {wheel, sdist, *(p.with_name(p.name + ".publish.attestation") for p in (wheel, sdist))}
    if sdist.name != f"{name}-{version}.tar.gz" or set(directory.iterdir()) - allowed:
        raise ValueError(f"Unexpected distributions in {directory}")
    wanted = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (wheel, sdist)}
    url = f"https://{host}/pypi/{name}/{version}/json"
    for attempt in range(12):
        try:
            with urlopen(url, timeout=10) as response:
                files = json.load(response)["urls"]
        except HTTPError as error:
            if error.code != 404:
                raise
            files = []
        if any(f["filename"] not in wanted or f["yanked"] for f in files):
            raise ValueError(f"Unexpected or yanked release file for {name} {version} on {host}")
        actual = {f["filename"]: f["digests"]["sha256"] for f in files}
        if any(actual[file] != digest for file, digest in wanted.items() if file in actual):
            raise ValueError(f"Digest mismatch for {name} {version} on {host}")
        if wanted == actual:
            print(f"Verified {wheel.name} and {sdist.name} on {host}")
            return
        if attempt < 11:
            time.sleep(5)
    raise RuntimeError(f"Release files missing from {url}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=("test.pypi.org", "pypi.org"))
    parser.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args()
    for directory in args.directories:
        verify(args.host, directory)
