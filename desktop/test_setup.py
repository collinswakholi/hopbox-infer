"""Check a distribution by installing it in a fresh, disposable workspace."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import zipfile


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distribution", type=Path)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--previous-setup", type=Path, help="Optional trusted previous installer")
    args = parser.parse_args()
    dist, work = args.distribution.resolve(), args.workspace.resolve()
    work.mkdir(parents=True, exist_ok=False)
    for line in (dist / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines():
        expected, name = line.split("  ")
        if Path(name).name != name or sha(dist / name) != expected:
            raise ValueError(f"Checksum mismatch for {name}")
    version = json.loads((dist / "PROVENANCE.json").read_text())["version"]
    setup = dist / f"HopBox-Infer-Setup-{version}.exe"
    with zipfile.ZipFile(dist / f"HopBox-Infer-{version}-Windows.zip") as package:
        files = {name.removeprefix("HopBox-Infer/"): hashlib.sha256(package.read(name)).hexdigest()
                 for name in package.namelist()}
        inventory = json.loads(package.read("HopBox-Infer/portable.json"))
    if {r["path"]: r["sha256"].lower() for r in inventory["files"]} != {
            k: v for k, v in files.items() if k != "portable.json"}:
        raise ValueError("The portable manifest does not match the shipped ZIP")
    env = dict(os.environ, TEMP=str(work), TMP=str(work), HOPBOX_STATE_ROOT=str(work / "state"),
               PATH=str(Path(os.environ["WINDIR"]) / "System32"))

    def install(exe, directory, success=True):
        result = subprocess.run([exe, "--quiet", "--no-launch", "--install-dir", directory],
                                cwd=work, env=env, timeout=180)
        if result.returncode != (0 if success else 1):
            raise RuntimeError(f"Unexpected exit {result.returncode} for {directory.name}")

    dest = work / "HopBox install"
    install(setup, dest)
    actual = {p.relative_to(dest).as_posix(): sha(p) for p in dest.rglob("*") if p.is_file()}
    if set(actual) != set(files) | {"installation.json"} or any(actual[k] != v for k, v in files.items()):
        raise ValueError("Installed payload differs from the Windows ZIP")
    if json.loads((dest / "installation.json").read_text())["version"] != version:
        raise ValueError("Installation version mismatch")
    report = work / "diagnostics.txt"
    subprocess.run([dest / "HopBox-Infer.exe", "--diagnose", report], cwd=work, env=env,
                   check=True, timeout=90)
    if version not in report.read_text(encoding="utf-8"):
        raise ValueError("Installed app did not report the expected version")
    print(f"Verified {len(files)} files and installed diagnostics", flush=True)

    def upgrade(target):
        previous = sha(target / "HopBox-Infer.exe")
        marker = target / "preserve.txt"
        marker.write_text("preserve")
        install(setup, target)
        backup, = work.glob(target.name + ".previous-*")
        if (sha(backup / "HopBox-Infer.exe") != previous or (backup / marker.name).read_text() != "preserve"
                or marker.exists() or sha(target / "HopBox-Infer.exe") != files["HopBox-Infer.exe"]):
            raise ValueError("Upgrade or previous installation recovery failed")
        print("Verified upgrade and backup for", target.name, flush=True)

    upgrade(dest)
    if args.previous_setup:
        legacy = work / "Legacy installation"
        install(args.previous_setup.resolve(), legacy)
        upgrade(legacy)
    unrelated = work / "Other files"
    unrelated.mkdir()
    marker = unrelated / "notes.txt"
    marker.write_text("keep")
    install(setup, unrelated, success=False)
    if list(unrelated.iterdir()) != [marker] or marker.read_text() != "keep":
        raise ValueError("Unrelated directory was changed")
    print("Unrelated folder refused without modifying its contents", flush=True)


if __name__ == "__main__":
    main()
