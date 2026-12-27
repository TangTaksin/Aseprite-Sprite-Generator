"""Build the extension package and GitHub Releases zip (standard library only).

    python tools/build_release.py --sync              Pack extension and sync to local Aseprite install
    python tools/build_release.py --uv path/uv.exe    Build distributable zip in dist/
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXTENSION = ROOT.parent / "extension-aseprite-generator"
PACKAGE = ROOT / "AsepriteSpriteGenerator.aseprite-extension"
FOLDER = "AsepriteSpriteGenerator"
SERVER_FILES = (
    "Start Server.bat", "launcher.py", "sd_server.py", "pyproject.toml", "uv.lock",
    "README.md", "CHANGELOG.md", "LICENSE", "THIRD_PARTY_NOTICES.md",
)


def extension_files(source: Path) -> Dict[str, Path]:
    names = ["main.lua", "local-ui-main.lua", "package.json", "LICENSE"]
    names += [f"libs/{p.name}" for p in sorted((source / "libs").glob("*.lua"))]
    files = {name: source / name for name in names}
    missing = [name for name, path in files.items() if not path.is_file()]
    if missing or len(names) == 4:
        sys.exit(f"[ERROR] Extension source is incomplete in {source}: {missing or 'libs/'}")
    return files


def check_versions(source: Path, tag: str) -> str:
    """Versions must match everywhere, otherwise the launcher misjudges extension updates."""
    versions = {
        "src/version.py": re.search(r'"(.+?)"', (ROOT / "src/version.py").read_text(encoding="utf-8"))[1],
        "pyproject.toml": re.search(r'^version = "(.+?)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)[1],
        "extension package.json": json.loads((source / "package.json").read_text(encoding="utf-8"))["version"],
    }
    if tag:
        versions["git tag"] = tag.removeprefix("v")
    if len(set(versions.values())) != 1:
        sys.exit(f"[ERROR] Versions do not match: {versions}")
    return versions["src/version.py"]


def write_zip(target: Path, files: Dict[str, Path]) -> None:
    target.parent.mkdir(exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, path in files.items():
            archive.write(path, name)
    temp.replace(target)
    print(f"[OK] {target} ({target.stat().st_size / 1e6:.1f} MB)")


def sync_runtime(files: Dict[str, Path]) -> None:
    """Overwrite only extension code files without touching sprite_profiles.json or last_settings.json."""
    runtime = Path(os.environ["APPDATA"]) / "Aseprite" / "extensions" / "aseprite-sprite-generator"
    for name, path in files.items():
        target = runtime / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    (runtime / "__info.json").write_text(json.dumps({"installedFiles": list(files)}), encoding="utf-8")
    print(f"[OK] Synced to {runtime}")


def build_release(version: str, uv: Path) -> None:
    files = {name: ROOT / name for name in SERVER_FILES}
    for path in sorted((ROOT / "src").iterdir()):
        if path.suffix in (".py", ".json"):
            files[f"src/{path.name}"] = path
    for path in sorted((ROOT / "sample").glob("*.png")):
        files[f"sample/{path.name}"] = path
    files[PACKAGE.name] = PACKAGE
    files["uv.exe"] = uv
    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        sys.exit(f"[ERROR] Missing files: {missing}")

    target = ROOT / "dist" / f"{FOLDER}-v{version}-windows.zip"
    write_zip(target, {f"{FOLDER}/{name}": path for name, path in files.items()})
    with target.open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    (target.parent / "SHA256SUMS").write_text(f"{digest}  {target.name}\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--extension", type=Path, default=DEFAULT_EXTENSION, help="extension source folder")
    parser.add_argument("--sync", action="store_true", help="also update the extension installed in Aseprite")
    parser.add_argument("--uv", type=Path, help="uv.exe to bundle; builds the release zip")
    parser.add_argument("--tag", default="", help="git tag that must match the version")
    args = parser.parse_args()

    source = args.extension.resolve()
    version = check_versions(source, args.tag)
    files = extension_files(source)
    write_zip(PACKAGE, files)
    if args.sync:
        sync_runtime(files)
    if args.uv:
        build_release(version, args.uv.resolve())


if __name__ == "__main__":
    main()
