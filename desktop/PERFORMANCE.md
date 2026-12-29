# HopBox Infer 1.0.1 · inference performance and output verification

The 1.0.1 candidate keeps the original FP32 models. **RPCC2** is the default for the desktop and for jobs that omit the color method. The desktop starts with **Grouped by trait** for CSV output. Select **Original order** for positional analysis scripts. The headless API preserves original order when csv_order is absent.

## Optional GrabCut refinement

Four paired runs on the i9-14900K and RTX 4070 Ti SUPER used a mixed folder of 16 photographs and 112 measured objects. The first, last and two evenly spaced files from each of the four validation groups were copied into one folder. Each job included RPCC2, QR with OCR fallback, measurements, outlines, JPEGs and grouped CSV export. Batch size was 1 and calibration was off. The persistent worker ran one warmup per mode before timing and alternated the order in each pair.

| Pair | Off (s) | On (s) | Added ms/photo |
|---|---:|---:|---:|
| 1 | 6.769 | 7.015 | 15.4 |
| 2 | 7.041 | 7.034 | −0.4 |
| 3 | 6.326 | 6.619 | 18.3 |
| 4 | 6.544 | 6.739 | 12.2 |

Median time increased from **6.657 to 6.877 seconds** (+3.3%). The median paired difference was **13.8 ms per photo**. The small negative difference in pair 2 illustrates timing variability. The CSV and 32 JPEGs repeated byte for byte within each mode. The earlier ten-photo Canon prototype test measured 42.4 ms per photo. Crop size, object count, label-reading time and CPU availability affect how much work overlaps. See [the larger scientific comparison](VALIDATION.md) for agreement with full OpenCV.

## Previous comparison with the optimized 1.0.1 worker

Three alternating pairs ran the same 11 full-resolution Canon photos on an i9-14900K with an RTX 4070 Ti SUPER using DirectML, batch 1 and RPCC2. Each job used a fresh process and included model loading, QR and OCR, measurements and writes. Calibration was off and the headless CSV kept original order. The control was the previous optimized portable executable. The candidate used the release build of the maintained worker.

| Run | Previous worker, s | Candidate, s |
|---|---:|---:|
| 1 | 8.503 | 6.611 |
| 2 | 13.245 | 11.948 |
| 3 | 8.002 | 5.923 |
| Median | 8.503 | 6.611 |

Median wall time fell **22.2%**. Median summed trait time fell from 2.847 to 0.389 seconds. Trait work overlaps other stages. Both builds slowed in the second pair, so these timings describe this workstation and workload. Every pair reproduced the entire 110-row, 118-column CSV and all 22 JPEGs byte for byte. The independent reference differed only in two fitted colour statistics, with maximum absolute difference 1.47 × 10⁻¹³.

- Local binary patterns use AVX2 on supported x64 processors for four interior pixels at a time. Scalar processing handles borders, incomplete groups and CPUs without AVX2. Both use the reference five-decimal offsets and double-precision interpolation.
- The two grey-level co-occurrence matrix reductions skip zero counts and preserve the order of all contributing entries. The standalone scientific DLL retains its scalar and dense calculations.
- OCR skips a low-confidence contrast retry only when the input pixels would be unchanged. The CRAFT resolution, line model, confidence threshold, rotations and CPU fallback are unchanged.

To reproduce the comparison, run the paired RPCC2 command below using the preceding optimized package as `$previous` and the new worker as `$current`. Use a fresh output directory. The earlier comparisons below used a different baseline.

## Earlier end-to-end comparison

Each run launched a fresh Windows process, loaded models and processed 11 distinct full-resolution photos from Data/119CANON. It read QR codes with OCR fallback, fitted the chart, measured 110 objects and wrote Features.csv plus 22 full-resolution JPEGs. Timings include initialization and shutdown. Interactive selection and desktop rendering are excluded.

The baseline is the previous local Rust 1.0.1 package. The migration report in [VALIDATION.md](VALIDATION.md) covers the earlier Python application. The two comparisons use different starting points.

| Hardware and method | Batch | Pairs | Before (s) | Optimized (s) | Time saved |
|---|---:|---:|---:|---:|---:|
| RTX 4070 Ti SUPER, RPCC2 | 1 | 3 | 19.158 | 7.172 | 62.6% |
| RTX 4070 Ti SUPER, CCM | 1 | 3 | 22.045 | 9.189 | 58.3% |
| CPU, CCM | 1 | 1 | 39.780 | 35.574 | 10.6% |
| Intel UHD 770, CCM | 2 | 1 | 77.005 | 74.588 | 3.1% |

NVIDIA times are medians of alternating baseline and optimized runs. The RPCC2 observations were 19.863, 18.237 and 19.158 seconds before, and 7.768, 6.877 and 7.172 seconds after optimization. The median throughput rose from 34.45 to 92.03 photos per minute. Median sampled process working set increased from 1,059 to 1,168 MiB. The CCM observations were 22.045, 21.424 and 22.262 seconds before, then 9.444, 8.757 and 9.189 seconds for the respective paired builds. CCM throughput rose from 29.94 to 71.82 photos per minute. CPU and integrated GPU results are individual checks only. The host had background work, including local builds during part of the Intel check. These measurements cannot establish a sustained Intel or CPU speedup. The baseline and candidate used identical explicit method and adapter choices within each pair.

On NVIDIA with CCM, median sampled peak host working set grew from 1,062 to 1,151 MiB. One-frame read-ahead, per-photo color tables and one overlapping export trade additional host memory for throughput. Median total board usage was 10,051 and 10,009 MiB respectively. Other graphics workloads were active. Those board-level numbers do not isolate this process and give no basis for claiming a VRAM saving. The CPU OCR option is still the main way to conserve GPU memory.

## Changes in measurement order

| Step | Observation | Implementation and check |
|---|---|---|
| Color correction | The first photo contained 387,093 distinct colors in 17,915,904 pixels. | Apply the existing FP32 kernel once per exact BGR triple, then expand the corrected values in parallel. The lookup is private to one photo. It falls back to the dense kernel on small, high-diversity or memory-constrained inputs. All 22 exported JPEGs and the CSV were byte-identical. |
| OCR | Two difficult labels spent 4.094 s in the line-recognition stage during the instrumented run. | Keep GPU CRAFT when eligible. Run the small recurrent line model on up to two CPU threads, retaining its original normalization, crops, retries and decoder. The corresponding stage took 0.545 s in the next trial. No reduced-precision graphs are shipped. |
| Mask reconstruction | Each detection was multiplying the full mask prototype, even for a small object. | Compute only the samples the existing bilinear kernel can reach, including the upper interpolation neighbors. Retain global coordinates and original accumulation order. The measured contour stage dropped from 0.406 to 0.185 s across the folder in successive trials. |
| Input tensors | Every frame was clearing, refilling and normalizing a multi-megabyte tensor serially. | Populate independent rows in parallel, explicitly overwrite all padding, and retain up to 64 MiB of reusable input capacity. Large allocations and CPU multi-image sessions still release their memory. |
| Feature extraction and exports | CSV calculation and two full-frame JPEG writes delayed each subsequent frame. | On discrete graphics with adequate host memory, allow one outstanding export. Run the chart JPEG and immutable trait calculations together. Apply outlines only after feature reads finish. Join in input order before writing the next row block. The staging directory is published only after all work and flushes succeed. |
| Image decoding and startup | JPEG decoding took 1.91 s across the 11 photos in a diagnostic run. A cold DirectML model session took over two seconds. | A zero-capacity channel allows one prefetched frame. Independently initialize the first chart and segmentation sessions when the discrete adapter and host budgets allow. Intel retains its measured chart-first startup order. CPU fallback discards incompatible GPU state. |

The incremental development runs took 20.75, 16.40, 14.14, 11.78 and 10.33 seconds after the palette, OCR, mask and tensor, export overlap, and decode/startup changes. Those are single-run diagnostics under variable load. Use the paired measurements above for overall speed. Overlapping stage durations cannot be summed into elapsed time. The first chart can be included in the startup timer.

## What still limits throughput

Cold DirectML graph initialization, CPU or Intel segmentation, CRAFT work on difficult labels, full-resolution feature extraction and JPEG encoding remain substantial costs. Reusing an open worker avoids most repeated initialization. Mixed aspect ratios or a short final batch can change the model input shape and trigger a new session. Limiting the number of resident graphs and releasing OCR after each discrete GPU job protects memory. Increasing batch size can cost more time or memory. The calibrated workflow uses the original-resolution pixels and unchanged image quality.

The exact palette scratch limit is 48 MiB for the lookup plus at most 6 MiB for the unique and mapped color lists. Color counts above a quarter of all pixels or 1,048,576 distinct colors revert to the full-frame calculation. Host memory gates reserve 1 GiB first. Prefetch and concurrent startup require a further 1 GiB of headroom, overlapped exports 512 MiB, and the palette 96 MiB. Discrete concurrent startup requires at least 6 GiB of remaining local GPU budget. These gates are estimates. They do not guarantee success under system-wide memory exhaustion.

## Verification and reproducibility

- Each paired comparison used the original column order, with exact byte comparisons of the CSV and both JPEGs for every photo. Independent same-device checks used the legacy scientific references. The only numeric differences relative to the original application were the two fitted color error statistics within the established tolerance. The prior frozen CPU discrepancy remains documented separately.
- The optimized mask trial reproduced 132 ordered polygons, including auxiliary objects, and all 110 reference masks against full-frame rasterization. A separate test compared reduced and dense prototype support at boundaries and mixed scales. A single RPCC3 trial matched the independent reference, with maximum absolute error 3.08e−11.
- All nine Rust tests available at that milestone passed. The numeric and geometric tests remain independent of the export permutation. The CSV test also exercised a custom class mapping, quoted values, optional metric columns and numeric LBP bin order.
- The Windows integration check displayed RPCC2 and Grouped by trait, read 11 photos, switched the calibration threshold, and exported ten rows with 143 fields. The desktop setting applies one stable permutation to both headers and values at the CSV writer. Column names, scale provenance and units are unchanged.
- Three consecutive calibrated RPCC2 jobs in a persistent worker took 5.76, 4.98 and 5.12 seconds. Each exported 110 rows × 143 columns. Rows matched by column name in both layouts. The exercise also covered duplicate paths, existing results, a corrupt image, missing charts, write errors, mixed resolutions, shared references, changed zoom, rectangular scaling, and early and mid-run cancellation. One early stop reported a closed decoder channel in the development run. The final build checks the stop flag on wake-up before classifying a closed channel as a failure. The worker test now requires the exact Stopped status and no partial output in both cases. Timings above precede that cancellation-message fix.

From a local checkout with the private validation inputs, use the following PowerShell commands. The independent validator defaults to the historical CCM comparison. The executable defaults to RPCC2. Select the method explicitly for benchmark comparisons.

```powershell
$py = '.\.build-env\Scripts\python.exe'
$previous = 'release\HopBox-Infer-Rust-1.0.1-optimized\HopBox-Infer.exe'
$current = 'release\HopBox-Infer-Rust-1.0.1-Windows-x64\HopBox-Infer.exe'
$ref = 'validation\rust-desktop\rpcc2\legacy0\119CANON\Features.csv'
& $py -B desktop\validate.py --exe $current --baseline-exe $previous --method rpcc2 --reference $ref --repeat 3 --output validation\rust-desktop\paired-rpcc2-check
& $py -B desktop\validate.py --exe $current --baseline-exe $previous --method ccm --vram --repeat 3 --output validation\rust-desktop\paired-ccm-check
& $py -B desktop\exercise.py $current validation\rust-desktop\check-worker
```

Use a fresh directory for each invocation. For diagnostic stage measurements set HOPBOX_TIMINGS=1 on a headless run. Local evidence is under validation/rust-desktop in perfBase, perfColor, perfLines, perfMask, perfOverlap, perfRead, perfPaired, perfPairedCpu, perfPairedIntel, perfDefault and stressOptimized. Tests on this workstation do not establish accuracy against a physical object or readiness for an independent Windows installation.
