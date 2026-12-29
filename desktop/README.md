# HopBox Infer 1.0.1 for Windows x64

## Launch

Close any running copy of HopBox Infer. Run **HopBox-Infer-Setup-1.0.1.exe** and choose an installation folder, or extract the entire Windows ZIP into a fresh folder and open **HopBox-Infer.exe** there. Keep the adjacent DLLs, models and resources together. Setup preserves an existing installation in a sibling folder with a `.previous-` suffix. Microsoft Edge WebView2 Runtime must be present on the machine. Once present, normal photo analysis works offline.

The native window and isolated processing worker are Rust. The window embeds the original HopBox HTML, CSS, logo, plots and JavaScript using WebView2. A private resource handler serves embedded files without opening a listening port. Progress travels over private pipes. There is no Python, Flask, C# or external browser process required for normal use. Windows starts its own WebView2 runtime processes.

Texture extraction automatically uses AVX2 on compatible x64 processors and falls back to the original scalar calculation on other processors. No setting or additional installation is needed. The measurements and column names are the same on both paths.

1. Choose **Import folder**. Hold Shift while clicking for the internal picker, which also accepts individual photos. Folder checkboxes select batches. Clicking a filename changes the preview.
2. Pick a compute device or leave Auto selected. **RPCC2** is the default color method for previews, batches and headless requests. CCM 3×3 and RPCC3 can be selected explicitly. **Chart** displays the reference chart. **Corrected** enables color plots. **Detections** shows object contours. Click the active preview again to see the original. Zoom with the wheel and drag to pan.
3. Optionally enable **Run settings → Refine outlines (GrabCut)** or **Physical measurements**. Inspect the detection outlines and chart before running.
4. Choose a results directory and click **Run folders**. Read Activity for timing, skips and calibration status. A successful folder contains Features.csv, Chart_Detections and Image_Predictions. Use a fresh destination for another run of the same folder.

**Filter photos** searches filenames in the current folder. It only changes the visible rows. The checked folders still determine which photos run. Press Enter in the filter to preview the first match, or press Down to move into the list. Use Up, Down, Home and End to move between filenames, Enter to preview, and Tab to leave the list. Empty the filter to show every filename again. **Clear** beside **Import folder** removes the imported list from the window and leaves files on disk untouched.

**Run settings** has six independently collapsible sections. Detection and Output start open. Click a heading or focus it and press Space or Enter. A closed section shows a summary and keeps its controls active for processing. Use **Collapse all** or **Expand all** in the header to change the whole panel. HopBox remembers which sections you left open on this computer. GrabCut and physical measurements still start off on each launch.

Drag the dividers to resize the side panels, the folder list and Activity. Run and Stop stay visible as you scroll through settings. The dropdowns use WebView2's built-in keyboard controls. Older runtimes may show standard system menus.

The importer excludes dot- and underscore-prefixed directories, known results folders and junctions. Conflicting folder names and duplicate output stems are rejected before processing. Files are staged in a temporary directory under the output root. A folder with rows becomes visible under its final name only when the CSV has been flushed and the folder can be renamed. Stop takes effect between operations. It discards the unfinished folder and keeps previously completed ones. A hard process or power failure can leave a hidden .hopbox-* staging directory. Such directories are incomplete.

## Refine outlines (GrabCut)

This switch starts **off**. Turn it on in the right panel and click **Detections** to inspect the boundaries used for measurement. Switching it clears an existing detection preview. In a headless request, set `settings.refine` to `true`. Omitting it retains the original detector outlines.

GrabCut adjusts the edges of each object mapped to **Measure** on the color-corrected photo, before computing pixel and metric geometry, color and texture. The same outlines appear in the detection preview and saved predictions. **Save hop outlines** controls only drawing on the exported JPEGs. QR reading, chart calibration and the CSV schema are unchanged. Record the switch setting with your experiment and use a consistent setting for comparisons.

Activity reports the worker limit, refined count and time for each photo. The worker uses half the available logical CPUs, rounded up, with a maximum of 16. It respects process affinity and reduces concurrency for large crops or limited memory. A discrete GPU can process the next image while the CPU refines up to two pending photos. Rows stay in input order.

The three iterations use original-resolution pixels and solve the graph only for undecided labels. If the fast solver cannot fit a usable model, the worker retries with OpenCV from the original mask. Very small or unsafe crops and collapsed refinements retain the original outline and produce an Activity warning. A detection preview without a usable chart shows the detector output and explains why refinement was unavailable. Batches still skip photos that cannot be color corrected.

## Physical measurements

The default is off. Enter the real size of the **colored face** of a patch, excluding all borders and gaps. No size is assumed. For a rectangle, width follows the chart columns and height follows its rows, even if the chart is turned in the image. Use a chart with the same patch dimensions throughout.

**Minimum valid patches** defaults to **12**. Any integer from **1 through 140** is allowed. Lowering it increases sensitivity to bad edges. An impossible minimum, such as 25 for a 24-patch chart, leaves the pixel traits intact and withholds the metric traits. The minimum is never silently reduced.

The preview and batch use the same measurements on the original decoded pixels. Detected grid cell centers determine the local axes. Nine intensity profiles per edge locate subpixel crossings between the face and the dark gap. Each edge needs six consistent profiles. The algorithm checks distinct cells, contrast, coverage, edge regularity and clipping. It rejects dimensional outliers with a median absolute deviation filter, then takes an arithmetic mean over all surviving patches. These are estimates across the painted face, independent of the color-fitting sample boxes.

- **Each photo** measures and validates its own scale.
- **Reference photo** uses only the chosen reference. It must have exactly one detected chart and pass the same calibration gates. The app checks every target for the same image dimensions, chart type and pitch on both axes within 3%. The target must still pass local quality checks. It never substitutes the target's own scale. A bad reference stops processing before any results are created.
- **Combined** uses s = (width_mm + height_mm) / (mean_width_px + mean_height_px). Multiply lengths by s and area by s². A difference greater than 5% between directional scales, relative to their mean, withholds combined metrics.
- **Independent axes** transforms original contour coordinates into the current chart basis, scales each component and recomputes geometry. This accounts for rotated axes. The bounding box is aligned with chart axes in this mode. Its extents include the transformed pixel footprint. The area and perimeter follow the original contour convention.

A grid spacing range above 5% of the median on either axis, very small cells or distorted axes block measurements. Green outlines mark accepted patches and orange outlines mark rejected ones. The caption identifies the count, minimum, means, reference and scale or failure reason. A missing chart required for color correction still skips the photo. A calibration failure alone preserves the original features.

**These are projected dimensions at the chart plane.** Perspective, lens distortion, chart manufacturing tolerance and hop height can bias results. Verify against independent ruler or caliper measurements under each acquisition setup before claiming physical accuracy. The thresholds check for common measurement errors. They do not certify accuracy.

### CSV schema

Each folder still produces one Features.csv with one row per measured object. All column names, values and units are the same in both layouts. The Hops mapping produces 118 columns with calibration off and 143 when enabled. Custom mappings retain Class when needed.

**CSV column order → Grouped by trait** is selected in the desktop window. Read the columns left to right in the following groups.

| Group | Contents |
|---|---|
| Identification | Image_name, ID, optional Class, QR_info |
| Physical size | Area in mm² and lengths in mm when enabled |
| Pixel size and location | Area, perimeter, diameter, ellipse axes and rectangle sides, then the bounding box |
| Shape | Aspect ratio, extent, solidity and orientation, then the seven Hu moments |
| Color | Mean, median, standard deviation, skew and kurtosis for blue, green and red |
| Texture | Entropy statistics for all channels, then all GLCM measures, then LBP bins 0–15 |
| Color correction | Method, fit and holdout errors |
| Calibration | Status and provenance, scales, patch dimensions, accepted and minimum counts, standard deviations |

Select **Original order** for scripts that use absolute column positions. Existing headless jobs default to this layout. Set `settings.csv_order` to `"grouped"` to request grouped output from the worker. In the original layout, enabling calibration appends these 25 columns after the existing fields.

```text
Patch_width_px, Patch_height_px, Patch_size, Patch_width_mm, Patch_height_mm
Valid_patches, Min_valid_patches, Patch_width_sd_px, Patch_height_sd_px
mm_per_px, mm_per_px_width, mm_per_px_height
Calibration_status, Calibration_scope, Calibration_method, Calibration_reference
RP_Area_mm2, RP_Perimeter_mm, RP_BB_w_mm, RP_BB_h_mm, RP_Equivalent_diameter_mm
RP_Major_axis_length_mm, RP_Minor_axis_length_mm, RP_Rect_long_mm, RP_Rect_short_mm
```

Patch_size is the mean of measured width and height in pixels. SD is the population standard deviation among accepted patches. Patch statistics describe each target, even in shared mode. The scale columns describe the applied calibration. Independent mode leaves the single combined scale blank. Unavailable values are empty. Diagnostic patch counts can be zero. The historical pixel ellipse labels are preserved. The metric major and minor axes and long and short rectangle sides are sorted by actual length.

## Devices and memory

Start with batch 1. Batch sizes 2, 4 and 8 are available. The worker groups compatible shapes and restores input order. It can reduce oversized batches and retry allocation failures in smaller pieces. Auto prefers discrete DirectML, then integrated graphics, then CPU. Intel uses generic DirectML kernels. Launch with `--cpu` to start on CPU or `--gpu-generic` to disable DirectML metacommands. A worker crash triggers a single CPU restart. The user should review Activity and restart the interrupted folder. Explicit unavailable devices report an error.

**Read labels → Use CPU for OCR to save GPU memory** leaves detection on the selected GPU. QR decoding always runs first. With automatic OCR, the worker uses CPU on integrated adapters and when the initial available local video memory budget is unknown or below 5 GiB. It can retry OCR on CPU after a GPU error. A large image can still exceed this estimate. In automatic mode, eligible discrete GPUs run the CRAFT text detector. The small recurrent line recognizer uses up to two CPU threads in both modes. Discrete GPU OCR sessions are released at the end of a job. FP32 models are retained. See [performance results](PERFORMANCE.md) for this build and [migration validation](VALIDATION.md) for the earlier OCR experiments.

**Detection model** accepts a trusted FP32 segmentation ONNX graph with matching adjacent bundle JSON. The file hash, input normalization and class indices are checked. Class mappings are stored per graph under %LOCALAPPDATA%\\HopBox-Infer\\desktop. Existing compatible mappings can be read from the older application. For optional trusted .pt conversion, set HOPBOX_EXPORTER_PYTHON and HOPBOX_EXPORTER_SCRIPT to absolute paths to the original external converter. That workflow alone needs a separate conversion environment.

## Build from the repository

The build compiles a small C++17 bridge to OpenCV's graph solver and random generator. Keep the headers, including `opencv2/imgproc/detail/gcgraph.hpp`, matched to the pinned OpenCV DLL. Recheck contour parity before changing OpenCV versions.

Use Windows x64, Visual Studio C++ Build Tools with the Windows SDK, the repository's pinned Rust 1.95.0 MSVC toolchain, LLVM with libclang, the Windows WebView2 Runtime, and dynamic vcpkg OpenCV 4.12.0 with opencv_world4 and wechat_qrcode. The build uses the repository's app/native-src, app/hopbox/static and development/native/ccp-worker sources. Preserve their paths.

Restore the existing 1.0.0 build inputs listed in docs/build-inputs-1.0.0.json. Packaging reads the FP32 model bundle, the app-local VC runtime seeds under development/installer/vc-runtime and the three native DLLs from the onnxruntime-directml 1.24.4 wheel under .build-env/Lib/site-packages/onnxruntime/capi. Python is only a source of those pinned DLLs and a validation environment. The installed vcpkg DLL hash must match the tested build. The package script deliberately fails if a pinned binary differs.

From the repository root, set VCPKG_ROOT or LIBCLANG_PATH if they differ from C:\\vcpkg and C:\\Program Files\\LLVM\\bin. Populate the Rust dependency cache once with network access if needed. The remaining steps can run offline.

```powershell
. .\desktop\env.ps1
cargo fetch --locked --manifest-path desktop/Cargo.toml --target x86_64-pc-windows-msvc
cargo test --release --locked --offline --manifest-path desktop/Cargo.toml
cargo build --release --locked --offline --manifest-path desktop/Cargo.toml
.\desktop\package.ps1
```

The script builds the portable binary separately from the developer executable. The portable worker resolves its models and ONNX Runtime beside the executable and uses embedded chart neutrals. The package includes the reference files for inspection. Packaging checks for local build paths and excludes the UI test harness.

Look under `release` for `HopBox-Infer-Rust-1.0.1-Windows-x64`, its ZIP and a matching `.zip.sha256` file. Compare the digest with `Get-FileHash -Algorithm SHA256` before distributing a copy. The archive contains a `portable.json` inventory listing each payload file and its digest. The Cargo version controls the executable metadata, UI, inventory and default package name. To make a second build, use `-Destination` with a fresh folder. Packaging never overwrites a release or publishes anything.

### Build the Windows installer and release files

On a clean committed checkout, use Python 3.12 and the .NET Framework 4.8 compiler on Windows. After packaging, run the following commands from the repository root. Choose new output folders for each build.

```powershell
.build-env\Scripts\python.exe -B desktop\distribute.py release\HopBox-Infer-Rust-1.0.1-Windows-x64 release\publish
.build-env\Scripts\python.exe -B desktop\test_setup.py release\publish validation\setup
```

The distribution tool verifies the portable inventory, refreshes the packaged documentation, archives the committed source and embeds the Windows ZIP in the setup wizard. Setup checks the embedded ZIP before extraction. The installed app runs independently of the wizard. Check SHA256SUMS.txt before distribution. The existing 1.0.0 build-input archive remains pinned by BUILD_INPUTS.json. Restore it with `python development/tools/prepare_build_inputs.py --download` before building from source.

## Headless use

`HopBox-Infer.exe --diagnose report.txt` records the OpenCV version, adapter list and graph hash. `HopBox-Infer.exe --job request.json` executes one job. Redirect stdout and stderr from a parent process to collect JSON events and diagnostics. A minimal batch request follows.

```json
{
  "photos": ["C:/photos/Tray1/IMG_0001.JPG"],
  "output": "C:/results/run01",
  "settings": {
    "device": "auto",
    "batch_size": 1,
    "ocr_cpu": true,
    "calibration": { "width_mm": 10.0, "minimum": 12 }
  }
}
```

The 10 mm value illustrates the file format. Replace it with the measured face size. Omit calibration to keep the legacy CSV. Add height_mm for a rectangle, independent for separate axes or reference for a shared photo path. Use mode chart, corrected or detections with a single photo to generate a preview. Set HOPBOX_TIMINGS=1 for per-stage timings in the headless stderr log. With overlapping stages, elapsed seconds are measured independently and cannot be added to obtain wall time. Developer-only ONNX profiling uses HOPBOX_PROFILE_DIR pointing to an existing directory. HOPBOX_THREADS controls the CPU ONNX thread limit.
