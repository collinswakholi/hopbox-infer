# HopBox Infer Rust desktop · local verification

This report records the initial migration milestone. See [the follow-up benchmarks](PERFORMANCE.md) for the optimized 1.0.1 worker, hybrid OCR, and grouped CSV checks. The original order remains available.

These comparisons cover the 1.0.1 worker. The qualified application, historical CSVs and datasets remain separate. The measured results below come from this Windows x64 workstation with the pinned FP32 graphs, ONNX Runtime DirectML 1.24.4, native OpenCV 4.12.0, Intel UHD Graphics 770 and NVIDIA GeForce RTX 4070 Ti SUPER. Device numbers below are local DXGI indices.

## Optional GrabCut in 1.0.1

The 170-photo comparison used 11 full-resolution Canon files, 25 test and 45 validation files at 2048 × 2048, and 89 additional full-resolution files up to 6016 × 4016. The selection excluded repeat filenames before the dataset export suffix and identical SHA-256 file hashes. Resized or separately named copies can still depict the same acquisition. These are regression checks on the local collection.

| RPCC2, RTX 4070 Ti SUPER, batch 1 | Photos | Measured objects | Different CSV rows | Different JPEGs |
|---|---:|---:|---:|---:|
| Default settings without refinement vs previous 1.0.1 | 170 | 995 | 0 | 0 |
| Refinement enabled vs full OpenCV GrabCut | 170 | 995 | 0 | 0 |

Each comparison covered four 118-column CSVs and 340 JPEGs. Both sets of exports matched their controls byte for byte. QR with OCR fallback was enabled on the Canon set and disabled elsewhere. Pheno Studio independently reproduced all 995 stock OpenCV masks and ordered contours, using the same crops and per-crop seed. The integrated worker matched every reference contour, expanded crop and rasterized measurement mask. One object used the OpenCV fallback. None retained the original outline. These tests establish agreement with the method. No manual outlines were available to judge boundary accuracy.

Additional tests covered four portrait inputs, CCM, RPCC3, batches of 1, 2, 4 and 8 with incomplete batches, calibration, CPU, Intel UHD 770 and NVIDIA inference. Device checks used the same images with refinement enabled and disabled, checking identifiers, unchanged calibration diagnostics and physical area calculations. The complete 170-photo reference comparison used NVIDIA. Constraining the worker to 1, 4 and 8 logical CPUs produced GrabCut limits of 1, 2 and 4. The normal 32-processor configuration used 16.

The WebView2 check verified the initial off state, switching on, invalidation of the detection preview and a calibrated export. The worker exercise covers switching on and off in one process, drawing independently of measuring, cancellation with pending exports, corrupt images, missing charts, output conflicts and repeated calibrated runs. The independent stock comparator and local photographs stay outside the distribution.

## Run settings review

WebView2 checks exercised all six settings sections, simultaneous open sections, collapse and expand all, a missing output path, a changed calibration summary and restoration of section layout after relaunch. The inspector showed the full default layout at 1400 × 900. The 950 × 650 check kept a scrollable settings list and visible Run and Stop buttons. The review also covered the color dropdown, Escape, resizing and a calibrated GrabCut export. The earlier 170-photo comparison tested the same inference code before these interface changes.

## Scientific comparison

The validation set is the 11 distinct full-resolution photographs in Data/119CANON. Canon_test duplicates are excluded. The verifier reads the original pipeline and the Rust executable independently. It demands identical row order, identifiers, names, labels, correction method and column order. Numeric comparisons use absolute tolerance 1e-10 or relative tolerance 1e-11. The table shows the largest observed absolute difference. Each comparison covers 110 rows × 118 columns with calibration off.

| Adapter | Method | Reference | Max difference | Failed fields |
|---|---|---|---:|---:|
| NVIDIA | CCM | frozen release and fresh original | 1.25e−14 | 0 |
| NVIDIA | RPCC2 | fresh original | 1.47e−13 | 0 |
| NVIDIA | RPCC3 | fresh original | 3.08e−11 | 0 |
| Intel | CCM | fresh original | 1.69e−14 | 0 |
| CPU | CCM | fresh original | 1.43e−14 | 0 |

Only CC_deltaE and CC_deltaE_holdout differed numerically in matched comparisons. The NVIDIA contour check compared all 132 ordered class/polygon pairs including auxiliary objects. All 110 measured crop hashes matched independent full-frame OpenCV fillPoly followed by cropping. The optimized rasterizer includes the contour's bounds before clipping. An earlier RPCC2 label discrepancy was fixed by matching the original rotated OCR crop geometry.

**Historical CPU discrepancy remains open.** Against the older CPU smoke CSV, both the current original program and the Rust port differ in the same 36 correction, color and texture fields. Maximum absolute deviation is 0.00011518121. There is no claim of exact agreement with that artifact or between different devices. Local frozen inputs remain under validation/public-release-vm-remaining-1.0.0/gpu. No baseline was rewritten.

## Calibration evidence

Six Rust tests passed. They cover 11, 12 and 13 valid patches at thresholds 1, 11, 12, 13, 14, 25 and 140, invalid dimensions and thresholds, rectangular faces at 0°, 27°, 90° and 147°, clipped, washed-out and irregular faces, duplicate cells, grid distortion, incompatible references, transformed contour geometry, blank metric values and mask clipping. A synthetic 30-pixel face recovered 30 pixels including both half-pixel boundaries. A 15 mm input gave 0.5 mm/px. The 20 × 10 contour produced 50 mm² with equal scales and 100 mm² with 0.5 and 1 mm/px.

Using **10 mm solely as a test input**, the 11 Canon photos returned 22–23 accepted faces per 24-patch chart. Per-image means spanned 140.15–141.28 px along chart columns and 143.40–144.22 px along rows. Each valid photo produced ten rows with 143 columns. These means measure intensity crossings along the chart axes. They can differ from legacy threshold rectangles and shrunken color-sampling boxes. No independent physical reference measurement was supplied.

Six additional 2048 × 2048 photos from Data/Final_2048_all/train/images produced 36 rows. Four calibrated and two retained pixel data only. The reasons were excessive directional disagreement and excessive variation in grid spacing. These trials exercise the safeguards and do not establish absolute physical accuracy. Measure patch faces and independent test objects at the acquisition plane before scientific use.

## Processing time and memory

Three alternating original and Rust launches used CCM, QR with fallback to printed text, image exports, batch 1 and calibration off. Each time includes process startup, model loading, all 11 photos, output and exit. Folder selection and drawing the GUI are excluded. These are development measurements from the processing migration, before the final post-job OCR session cleanup and UI changes. See the separate portable worker trial below.

| NVIDIA mode | Seconds per 11 photos | Photos/min | Peak RSS MiB | Peak board MiB |
|---|---:|---:|---:|---:|
| Original, median | 33.135 | 19.92 | 2,422 | 2,070 |
| Rust with DirectML OCR, median | 18.665 | 35.36 | 1,117 | 6,486 |
| Rust with CPU OCR, median | 20.863 | 31.63 | 2,265 | 2,075 |

The original times were 38.508, 33.135 and 32.140 seconds. Rust took 18.686, 18.228 and 18.665 seconds. The median fell by 43.7% with GPU OCR. In a separate three-run series with the portable worker, CPU OCR took 20.945, 20.686 and 20.863 seconds. GPU peaks there were 3,253, 2,075 and 2,075 MiB. An earlier individual CPU OCR trial took 24.914 seconds. Rust stage totals in seconds, taking the median of each stage across the three runs, were 4.474 for decode and segmentation, 1.162 for chart detection, 4.202 for color, 4.513 for labels, 1.957 for features and 1.606 for image and CSV writing. Startup and shutdown are outside those stage timers.

RSS is the sampled sum of process and child working sets at roughly 150 ms intervals. GPU memory comes from nvidia-smi sampling total board usage at approximately 350 ms intervals. It includes unrelated graphics work and can miss brief peaks. The 4,411 MiB difference compares medians. Individual runs can include other GPU users.

### Why the portable version keeps FP32 OCR

A difficult corrected label from IMG_0002.JPG contained 11 text crops. An isolated probe observed 94 MiB before OCR, 189 MiB after loading both models, 4,487 MiB after CRAFT text detection and 4,492 MiB after recognizing lines. Most of the increase occurred during detection. This is consistent with feature maps and DirectML working buffers dominating the cost. These readings do not attribute individual allocations.

The tested weight-only path found no eligible constant-weight matrices in the convolutional CRAFT detector. The English recognizer has three eligible matrices. Operator eligibility is described in the [ONNX Runtime quantization guide](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#quantize-to-int4uint4). A temporary MatMulNBits experiment used the installed runtime's 4-bit and 2-bit packing functions with 32-row blocks. No model in the source or package was replaced.

| Recognizer | File bytes | Lines changed from FP32 |
|---|---:|---:|
| FP32 | 15,136,751 | 0 / 11 |
| 4-bit matrices | 14,168,670 | 3 / 11 |
| 2-bit matrices | 14,096,926 | 8 / 11 |

CPU and DirectML sessions gave the same counts. These counts show disagreements with the FP32 recognizer on one image. No ground-truth transcription was used. Each low-bit variant saved under 1 MiB on disk. CPU OCR retained the reference labels on all 11 photos and cut sampled board usage by 4,411 MiB. It trades processing time and host RAM for graphics memory. On discrete graphics the worker discards the OCR sessions at the end of each batch job, including cancellation.

## Device and batch checks

All of the following trials produced the expected 110 rows compared with the original on the same device. Times below are seconds per folder. Except where specified, these are individual observations. Other workloads varied, so small differences between batch sizes should be treated cautiously.

| Adapter | Batch 1 | Batch 2 | Batch 4 | Requested batch 8 |
|---|---:|---:|---:|---:|
| NVIDIA | 18.665 median | 19.060 | 19.265 | 20.075 |
| CPU | 39.549 | 39.345 | 41.434 | 37.687 |
| Intel | 122.819 before tuning | 68.304 | 72.554 | 71.705 with batch capped at 4 |

The original CPU run took 61.734 seconds. In a two-photo thread sweep, 8, 16 and 24 CPU threads took 11.33, 10.39 and 9.95 seconds respectively. The worker caps ONNX threads at the available parallelism up to 24. One CPU batch-8 request dropped to 4 under memory pressure and ran all eight together in the separate trial above.

The original Intel batch-2 run took 87.486 seconds. The first Rust implementation took 115.483 seconds. Starting the Intel chart detector on the first real image before initializing the larger graph reduced the same run to 68.304 seconds. The 122.819 observation predates that fix. Full Intel batch 8 is unverified. Memory checks prevented it on this host. DirectML provider profiles contained real hardware kernels for segmentation and chart inference on both adapters. NVIDIA OCR used both DirectML and CPU kernels. Integrated graphics used CPU for OCR.

## Portable and desktop checks

The portable worker ran with PATH limited to Windows System32 and a separate working directory. The ready event arrived after 48 ms, before lazy model loading. Three successive full calibrated NVIDIA runs in the same worker took 16.226, 15.544 and 16.047 seconds. The median was 16.047 seconds. All three output tables were identical. The first 118 columns also matched the installed reference within tolerance. Board readings immediately after those jobs were 2,701, 2,701 and 3,878 MiB. Cached detection sessions remain, and memory can persist after OCR teardown.

The worker rejected duplicate file stems and ambiguous folder names, preserved existing results, reported a corrupt JPEG, correctly skipped a blank chartless image, and rejected a file used as an output directory. Cancelling a running folder left no visible output. The same worker handled further jobs and shut down cleanly. A shared reference gave one common scale on three compatible photos. Replacing it with corrupt data blocked the next run. Different resolutions and a real same-resolution zoom change withheld metrics. Mixed inputs kept their row order across an incomplete final batch. A minimum above chart capacity preserved the ten pixel rows and left metrics blank. A separate rectangular trial produced distinct axis scales.

A test-only native WebView2 build imported 11 files, opened a corrected preview with 24 plot entries, proved a cache hit and invalidation after a threshold change, withheld the scale for 23 accepted patches at a minimum of 24, accepted the same preview at 12, set CPU OCR and exported one 10-row photo. The UI script started about 79 ms after navigation in one run. The first CPU corrected preview took 1.32 seconds. These numbers exclude OS launch and window creation. The 1.0.1 window also navigated a simulated 50,000-photo list to the final entry in 61.5 ms with 24 rows rendered. This measured list interaction only, excluding discovery of files on disk. The original dataset was restored for preview and export.

## Limits of testing

An independent clean Windows VM, offline first launch on a fresh machine, forced GPU initialization failure, forced allocator exhaustion, a full disk or read-only volume during export, a power cut, a long-duration memory soak and physical measurements against a ruler or calipers remain unverified. Large-collection interaction on a network drive and every optional custom model also remain unverified. This build requires an existing WebView2 Runtime. The Windows binaries are unsigned.

## Reproduction

Use the source validation environment described in README.md, with the original app, psutil, NumPy and OpenCV available. The quantization probe also needs onnx, the pinned onnxruntime-directml package and nvidia-smi. These are external verification tools. Use an unused destination for each invocation and choose device indices from the local diagnostic output.

```powershell
$exe = 'release\HopBox-Infer-Rust-1.0.1-Windows-x64\HopBox-Infer.exe'
$py = '.\.build-env\Scripts\python.exe'
& $py -B desktop\validate.py --exe $exe --legacy --repeat 3 --vram --output validation\rust-desktop\recheck
& $py -B desktop\validate.py --exe $exe --contours --output validation\rust-desktop\masks-recheck
& $py -B desktop\validate.py --exe $exe --legacy --method rpcc2 --output validation\rust-desktop\rpcc2-recheck
& $py -B desktop\validate.py --exe $exe --ocr-cpu --repeat 3 --vram --output validation\rust-desktop\cpu-ocr-recheck
& $py -B desktop\exercise.py $exe validation\rust-desktop\stress-recheck
& $py -B desktop\exercise.py $exe validation\rust-desktop\grabcut-recheck --refine
& $py -B desktop\ocr_probe.py --adapter 1
```

For RPCC3, change the method and output path. For CPU or Intel use --device cpu or --device dml:0 with --legacy. The validation script reports frozen comparisons separately from newly generated same-device comparisons. The results.json files and image-level logs remain local under validation/rust-desktop. Key directories include paired, finalMasks, ocrfix, rpcc3fix, benchcpu, finalIntel, intelChart, intelChart4, intelChart8, cpu8solo, lowmemFinal and stressFinal. The production package excludes the UI automation feature, all test images, photo paths, Python tooling and experimental models.
