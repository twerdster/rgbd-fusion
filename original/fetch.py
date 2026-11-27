"""Fetch, verify and preserve the author-provided MATLAB release locally."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import stat
import tempfile
import urllib.request
import zipfile


HERE = Path(__file__).resolve().parent


def checked_files(archive: bytes, manifest: dict) -> dict[str, bytes]:
    if len(archive) != manifest["archive_bytes"]:
        raise ValueError("Archive size differs from the recorded release")
    if hashlib.sha256(archive).hexdigest() != manifest["archive_sha256"]:
        raise ValueError("Archive SHA256 differs from the recorded release")
    expected = {item["path"]: item for item in manifest["files"]}
    files: dict[str, bytes] = {}
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        for info in zipped.infolist():
            name = PurePosixPath(info.filename)
            if name.is_absolute() or ".." in name.parts or "\\" in info.filename:
                raise ValueError("Unsafe archive path")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("Archive symlinks are not supported")
            if info.is_dir():
                if info.filename != "data/":
                    raise ValueError("Unexpected directory in archive")
                continue
            record = expected.get(info.filename)
            if record is None or info.filename in files:
                raise ValueError("Unexpected or duplicate archive file")
            if info.file_size != record["bytes"]:
                raise ValueError(f"Size mismatch: {info.filename}")
            content = zipped.read(info)
            if hashlib.sha256(content).hexdigest() != record["sha256"]:
                raise ValueError(f"Hash mismatch: {info.filename}")
            files[info.filename] = content
    if files.keys() != expected.keys():
        raise ValueError("Incomplete archive")
    return files


def main() -> None:
    manifest = json.loads((HERE / "MANIFEST.json").read_text())
    destination = HERE / "vendor"
    archive_name = "rgbd_fusion.zip"
    if destination.exists():
        if destination.is_symlink():
            raise ValueError("Destination must not be a symlink")
        archive = (destination / archive_name).read_bytes()
        files = checked_files(archive, manifest)
        for name, content in files.items():
            target = destination / name
            if target.is_symlink() or (target.parent != destination and target.parent.is_symlink()):
                raise ValueError(f"Unexpected symlink: {name}")
            if target.read_bytes() != content:
                raise ValueError(f"Preserving modified original; cannot verify {name}")
        print(f"Verified unchanged archive and {len(files)} files in original/vendor/")
        return
    print("Original release terms apply; see original/README.md. Downloading from author site.")
    with urllib.request.urlopen(manifest["upstream_archive"], timeout=60) as response:
        archive = response.read(manifest["archive_bytes"] + 1)
    files = checked_files(archive, manifest)
    # Stage the whole verified release before renaming; never merge over user files.
    with tempfile.TemporaryDirectory(dir=HERE, prefix=".fetch-") as temporary:
        staged = Path(temporary) / "vendor"
        staged.mkdir()
        (staged / archive_name).write_bytes(archive)
        for name, content in files.items():
            target = staged / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        if destination.exists():
            raise FileExistsError("Destination appeared during download; nothing overwritten")
        staged.rename(destination)
    print(f"Verified archive and {len(files)} unchanged files in original/vendor/")


if __name__ == "__main__":
    main()
