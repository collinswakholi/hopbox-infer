# Build HopBox Infer 1.0.3 for Windows x64

Use PowerShell 7, the pinned Rust 1.95.0 MSVC toolchain, Visual Studio Build Tools with the Windows SDK, LLVM with libclang and dynamic vcpkg OpenCV 4.12.0 with opencv_world4 and wechat_qrcode. Set VCPKG_ROOT or LIBCLANG_PATH if they differ from C:\vcpkg and C:\Program Files\LLVM\bin. Packaging verifies the OpenCV DLL against the qualified build. The .NET Framework 4.8 compiler builds the separate setup wizard. Python 3.12 supports packaging and verification. The installed desktop runs without Python or WebView2.

## Prepare dependencies

Run from the repository root. The model bundle and redistributable DLLs remain pinned to docs/build-inputs-1.0.0.json. The native runtime comes from the ONNX Runtime DirectML wheel. The release package checks their hashes. Keep app/native-src, app/hopbox/static/branding and development/native/ccp-worker in their original locations.

```powershell
py -3.12 -m venv .build-env
.\.build-env\Scripts\python.exe -m pip install onnxruntime-directml==1.24.4
.\.build-env\Scripts\python.exe development/tools/prepare_build_inputs.py --download
cargo fetch --locked --manifest-path desktop/Cargo.toml --target x86_64-pc-windows-msvc
```

For an offline build, populate the dependency caches first and supply an existing verified input archive with the preparation script's --archive option.

## Build and test

```powershell
.\desktop\package.ps1 -Test -NoZip
$app = 'release\HopBox-Infer-Rust-1.0.3-Windows-x64'
& "$app\HopBox-Infer.exe" --diagnose
```

The package step runs the Rust library and measurement tests, remaps private build paths and excludes UI test hooks. It refuses to overwrite an existing destination. Use -Destination for a fresh output directory. For development builds, dot-source desktop/env.ps1 first.

## Package a clean revision

Run from a clean committed checkout. Use new directories each time. The distribution script checks the portable files, embeds the Windows ZIP in Setup, archives source from Git HEAD and writes a license archive, provenance and SHA256SUMS.txt. The installer test installs only into its new workspace. Pass --previous-setup with a local copy of the trusted previous installer for an upgrade test.

```powershell
.\.build-env\Scripts\python.exe -B desktop/distribute.py $app release/publish
.\.build-env\Scripts\python.exe -B desktop/test_setup.py release/publish validation/setup
```

The release assets are unsigned. Keep SHA256SUMS.txt, the source ZIP, the license ZIP and the runtime package together. The historical manual 1.0.0 workflow builds the former Python application. Use the commands above to prepare the Rust release.
