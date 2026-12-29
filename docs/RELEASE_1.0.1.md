# HopBox Infer 1.0.1 for Windows x64

[Download the installer](https://github.com/collinswakholi/hopbox-infer/releases/download/v1.0.1/HopBox-Infer-Setup-1.0.1.exe) · [Portable ZIP](https://github.com/collinswakholi/hopbox-infer/releases/download/v1.0.1/HopBox-Infer-1.0.1-Windows.zip) · [User guide](https://github.com/collinswakholi/hopbox-infer/blob/v1.0.1/desktop/README.md)

This release moves photo processing into a Rust worker and keeps the familiar desktop controls in a Windows WebView2 window. Photos stay on your PC. Python and a separate browser are unnecessary for normal use.

## What changed

- Search large photo lists and collapse any of six settings categories. The window remembers which sections you leave open.
- Turn on **Physical measurements** to estimate lengths and areas from the coloured chart patches. Enter the measured patch size in millimetres. The minimum starts at 12 valid patches and can be changed. Failed calibration keeps pixel values and leaves metric results blank.
- Try **Detection → Refine outlines (GrabCut)** to adjust object boundaries with automatic CPU thread scaling. It starts off. Review the detection preview before using refined measurements.
- Reduce GPU memory use with the CPU OCR option. QR reading runs first.
- Save CSV columns grouped by trait, or select **Output → CSV column order → Original order** for existing scripts.

## Comparing results

**RPCC2 is the default colour correction.** Select the same method and refinement settings throughout a study. To reproduce a previous CCM run, choose CCM explicitly. Physical measurements estimate projected dimensions at the chart plane. Check them against physical standards for your setup.

## Installation

Close HopBox before upgrading. The installer preserves an existing installation in a sibling backup folder. For portable use, extract the entire Windows ZIP. Both options require Microsoft Edge WebView2 Runtime. The setup wizard also uses .NET Framework 4.8.

The binaries are unsigned. Verify your download against **SHA256SUMS.txt**. See [validation and remaining limitations](https://github.com/collinswakholi/hopbox-infer/blob/v1.0.1/desktop/VALIDATION.md) and [performance measurements](https://github.com/collinswakholi/hopbox-infer/blob/v1.0.1/desktop/PERFORMANCE.md). A fresh offline Windows VM and physical AMD GPU remain unverified for 1.0.1.

The source archive includes the build and setup scripts. **BUILD_INPUTS.json** points to the unchanged model and runtime seeds in the [1.0.0 release](https://github.com/collinswakholi/hopbox-infer/releases/tag/v1.0.0).
