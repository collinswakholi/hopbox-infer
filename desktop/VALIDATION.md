# HopBox Infer 1.0.3 validation

## Release executable

All 170 photos completed on each device. There were no skipped photos, missing charts, unexpected CPU recoveries or differences from the corresponding reference. Both the refined development build and the separately built release executable passed. The table reports the release executable, with diagnostic files enabled and one pass per device.

| Device | Total time | Seconds per photo | Peak worker RAM | Matched files |
|---|---:|---:|---:|---:|
| Core i9-14900K | 417.25 s | 2.454 | 3,283 MiB | 684/684 |
| Intel UHD 770 | 726.55 s | 4.274 | 4,669 MiB | 684/684 |
| RTX 4070 Ti SUPER | 37.22 s | 0.219 | 1,734 MiB | 684/684 |

Separate two-photo ONNX profiles confirmed CPU execution for CPU mode and DirectML execution for the hop and chart models on both GPUs. Intel used CPU OCR by design. On NVIDIA, the text detector used DirectML and CPU nodes and text recognition used CPU. These profiles sample model placement outside the timed runs.

## Additional checks

- Ten Rust library tests and six measurement tests passed, including contour rasterization, exact color mapping, GrabCut behavior and calibration thresholds.
- Separate NVIDIA checks exercised GrabCut in preview and batch, cancellation and retry, mixed image dimensions, partial batches, existing results, replaced references and incompatible chart spacing. Low patch counts retained pixel measurements and withheld metric traits.
- Three successive runs of the 11 Canon photos with calibration and GrabCut produced 110 rows per run. Original and grouped CSV layouts preserved the same values.
- The refined desktop was inspected at its minimum window size, a wider layout and 125% UI scale. The photo list was also exercised with 50,000 generated entries.

## Comparison procedure

Use the same device, FP32 models, adapter settings, input order and [folder workload](PERFORMANCE.md) for every version. The private validation collection has 170 distinct photos across four groups. The harness checks input hashes and compares against retained 1.0.1 results for each device and the local 1.0.2 control. No personal photos or outputs are distributed.

Each complete pass must match all 684 SHA-256 entries. These include four Features.csv files with 995 rows and 118 columns, 340 exported JPEGs, 170 chart records and 170 object records. The records cover 1,688 detections, ordered contours, boxes and 995 mask hashes per pass. The harness also checks processed counts, job settings, failed jobs, skipped inputs and unexpected CPU recovery.

## Limits

The reference comparison tests reproducibility under the specified settings. Agreement across different devices is outside this check. Review label readings and outlines when using a new acquisition setup. Metric traits estimate projected dimensions at the chart plane. Check physical accuracy independently with a ruler or calipers because perspective, lens distortion and height above that plane can introduce errors.
