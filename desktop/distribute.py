"""Prepare the Windows release locally from a verified desktop package and Git HEAD."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
INSTALLER = ROOT / "development/installer"
BRAND = ROOT / "app/hopbox/static/branding"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_setup(archive, target, version):
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        identity = Path(tmp) / "Branding.cs"
        identity.write_text(f'''using System.Reflection;
[assembly: AssemblyVersion("{version}.0")]
[assembly: AssemblyFileVersion("{version}.0")]
[assembly: AssemblyProduct("HopBox Infer")]
[assembly: AssemblyTitle("HopBox Infer Setup")]
[assembly: AssemblyCompany("Collins Wakholi")]
public static class Branding {{
    public const string Name = "HopBox Infer";
    public const string Version = "{version}";
    public const string PayloadHash = "{digest(archive).upper()}";
}}
''', encoding="utf-8")
        manifest = Path(tmp) / "desktop.manifest"
        xml = (INSTALLER / "app.manifest").read_text(encoding="utf-8")
        manifest.write_text(xml.replace('version="1.0.0.0"', f'version="{version}.0"'), encoding="utf-8")
        subprocess.run([
            compiler, "/nologo", "/target:winexe", "/platform:x64", "/codepage:65001",
            "/optimize+", "/define:DESKTOP_PAYLOAD", f"/win32manifest:{manifest}",
            "/r:System.Windows.Forms.dll", "/r:System.Drawing.dll", "/r:System.Web.Extensions.dll",
            "/r:System.IO.Compression.dll", "/r:System.IO.Compression.FileSystem.dll",
            "/r:System.Management.dll", f"/win32icon:{BRAND / 'hopbox.ico'}",
            f"/resource:{BRAND / 'hopbox.png'},HopBoxLogo", f"/resource:{archive},HopBoxPayload",
            f"/out:{target}", identity, INSTALLER / "Setup.cs",
        ], check=True)


def package_files(folder, version):
    inventory = json.loads((folder / "portable.json").read_text(encoding="utf-8-sig"))
    if inventory["version"] != version or inventory["app"] != "HopBox Infer":
        raise ValueError("Desktop package version or name mismatch")
    paths = {}
    for item in inventory["files"]:
        name = item["path"]
        path = folder / name
        if (not path.resolve().is_relative_to(folder) or PurePosixPath(name).as_posix() != name
                or ".." in PurePosixPath(name).parts or "\\" in name or ":" in name or name in paths):
            raise ValueError(f"Unexpected package path {name}")
        if digest(path) != item["sha256"].lower():
            raise ValueError(f"Changed portable file {name}")
        if name in ("README.md", "PERFORMANCE.md", "VALIDATION.md"):
            path = ROOT / "desktop" / name
        elif name in ("NOTICE", "LICENSE", "THIRD_PARTY_NOTICES.md"):
            path = ROOT / name
        paths[name] = path
        item["sha256"] = digest(path).upper()
    disk = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    if disk != set(paths) | {"portable.json"}:
        raise ValueError("Files outside the portable inventory")
    return paths, inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portable", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    folder, out = args.portable.resolve(), args.destination.resolve()
    subprocess.run(["git", "diff", "--ignore-cr-at-eol", "--exit-code", "--quiet", "HEAD"],
                   cwd=ROOT, check=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    version = tomllib.loads((ROOT / "desktop/Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
    paths, inventory = package_files(folder, version)
    out.mkdir(parents=True, exist_ok=False)
    prefix = f"HopBox-Infer-{version}"
    archive = out / f"{prefix}-Windows.zip"
    # Some vendored files predate the ZIP timestamp range. Clamp metadata only.
    with (zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=1,
                          strict_timestamps=False) as app,
          zipfile.ZipFile(out / f"{prefix}-Licenses.zip", "x", zipfile.ZIP_DEFLATED,
                          strict_timestamps=False) as licenses):
        for name, path in paths.items():
            app.write(path, "HopBox-Infer/" + name)
            if name.startswith("licenses/") or name in ("NOTICE", "LICENSE", "THIRD_PARTY_NOTICES.md"):
                licenses.write(path, name)
        app.writestr("HopBox-Infer/portable.json", json.dumps(inventory, indent=2))
    build_setup(archive, out / f"HopBox-Infer-Setup-{version}.exe", version)
    subprocess.run(["git", "archive", "--format=zip", f"--prefix={prefix}/",
                    f"--output={out / (prefix + '-Source.zip')}", commit], cwd=ROOT, check=True)
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "SECURITY_AND_STARTUP.md",
                 "desktop/VALIDATION.md", "desktop/PERFORMANCE.md", "desktop/HOW_TO_INSTALL.txt"):
        shutil.copyfile(ROOT / name, out / Path(name).name)
    shutil.copyfile(ROOT / "desktop/README.md", out / "BUILD.md")
    shutil.copyfile(ROOT / "docs/build-inputs-1.0.0.json", out / "BUILD_INPUTS.json")
    provenance = {
        "version": version, "commit": commit, "platform": "Windows x64",
        "application_sha256": digest(paths["HopBox-Infer.exe"]),
        "embedded_zip_sha256": digest(archive), "onnxruntime": inventory["onnxruntime"],
        "opencv": inventory["opencv"], "signed": False,
    }
    (out / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    checksums = "".join(f"{digest(p)}  {p.name}\n" for p in sorted(out.iterdir()))
    (out / "SHA256SUMS.txt").write_text(checksums, encoding="ascii")
    print(checksums)


if __name__ == "__main__":
    main()
