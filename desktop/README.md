# HopBox Infer 1.0.3

**Windows x64.** Open `HopBox-Infer.exe` in its distribution folder. Keep the DLLs, models and resources alongside it. Normal use works offline.

## Measure a folder

1. Choose **Import folder** or drop photos into the window. Check the folders to run. Filtering changes only the preview list.
2. Select a photo. **Chart** checks the calibration target, **Corrected** shows the color adjustment, **Color plots** compares patches, and **Detections** shows the measured outlines. Click the active preview again for the original.
3. Open **Output**, choose a fresh results folder, then click **Run folders**. Watch **Activity** for skipped photos and warnings.

Each completed folder contains **Features.csv**, **Chart_Detections** and **Image_Predictions**. Stop discards the unfinished folder. A hidden `.hopbox-*` directory after an interruption is incomplete. Existing results are protected. Run folders with the same name separately.

## Choose settings

- **Detection** defaults to automatic device selection, batch size 1, 2048 px and 58% confidence. Optional GrabCut changes the outlines and measurements. It starts off and scales CPU threads automatically.
- **Detection model** accepts an ONNX file with matching bundle JSON. Check the class mapping before running. Conversion of a trusted .pt file requires separately configured external tools.
- **Physical measurements** starts off. Enter the width and height of the colored patch face in millimeters, excluding gaps. Square patches use one side. Set **Minimum valid patches** from 1 to 140. The default is 12.
- **Color correction** defaults to RPCC2 with gamma correction and white balance.
- **Label reading** tries QR first and then OCR. Select **Use CPU for OCR** to reduce graphics memory usage. Check important IDs against the photographs.
- **Output** groups columns by trait by default. Choose original order for older analysis scripts. The headless default remains original order.

## Understand calibration

Green patch outlines are accepted. Orange outlines are excluded. HopBox averages all accepted face dimensions after filtering. Combined scale divides the sum of real width and height by the sum of their average pixel widths and heights. Lengths scale linearly and areas use the squared scale. Independent axes transform the contour into physical coordinates before measuring it.

Use **Each photo** unless the camera and chart remain fixed. Shared calibration requires a single valid reference chart. A different resolution or chart spacing change above 3% prevents applying the shared scale. Excessive perspective or more than 5% disagreement between combined axes can also withhold measurements. Check `Calibration_status`. Unavailable metric values stay blank. A missing chart prevents color correction and skips the photo.

The standard CSV has 118 columns, or 143 with calibration. Original pixel fields retain historical axis naming. Metric major and minor axes are ordered by physical length. The results estimate projected size at the chart plane. Check accuracy against a ruler or calipers for your camera setup.

## Navigate

Click **Focus view** for more image space. **Restore panels** returns to the same selection. Use the wheel to zoom, drag to pan and **Reset view** to fit. Arrow keys, Home and End change the selected photo. Shift-click **Import folder** for individual files. Drag the dividers to resize panels. Click the HopBox logo for version information.

Run `HopBox-Infer.exe --cpu` to start with CPU selected. The command-line interfaces `--diagnose`, `--job request.json`, `--worker` and `--gpu-generic` remain available.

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

For optional conversion of trusted checkpoints, set HOPBOX_EXPORTER_PYTHON and HOPBOX_EXPORTER_SCRIPT to absolute paths in a separate conversion environment. Version 1.0.3 stores its desktop preferences under %LOCALAPPDATA%\HopBox-Infer-1.0.3\desktop.
