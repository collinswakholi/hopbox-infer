# HopBox Infer 1.0.3 performance

## Timing a folder

A fresh worker processed 170 distinct photos in four ordered requests of 11, 25, 45 and 89 photos. Each time includes model initialization, image processing and export through the final completion event. Desktop startup, worker teardown and subsequent file comparisons are excluded. No photo predictions were reused.

The workload used FP32, 2048 px detection, batch size 1, a 0.58 threshold, RPCC2, gamma, white balance, QR with OCR fallback, grouped CSV columns, outlines and two full-resolution JPEGs per photo. Physical measurements and GrabCut were off. The worker used a limit of 24 ONNX threads with model-specific caps. Tests ran locally on Windows with ONNX Runtime 1.24.4 and OpenCV 4.12.0.

## Timing trials on an RTX 4070 Ti SUPER

These paired trials used the refined desktop before distribution packaging. Each run matched all 344 exported files from the same device. These trials excluded diagnostic chart and object exports.

| First version in pair | 1.0.1 elapsed | Refined 1.0.3 elapsed | Time saved |
|---|---:|---:|---:|
| 1.0.1 | 67.02 s | 38.21 s | 42.99% |
| 1.0.3 | 62.09 s | 37.19 s | 40.10% |
| 1.0.1 | 67.92 s | 39.59 s | 41.72% |

Median savings across the three pairs were **41.72%**. Median elapsed time for 1.0.3 was **38.21 s**, about 225 ms per photo. The timing varies with host load. The sampled worker peak was 7.39 GiB of dedicated graphics memory in each 1.0.3 trial, down from 8.74 GiB in the local 1.0.2 comparison. This still exceeds the 1.0.1 footprint. Mixed image sizes, larger batches, custom models and large OCR regions can increase it further.

## Choosing a device

On this PC, the Core i9-14900K completed the full release check in 417.25 seconds, compared with 726.55 seconds on the integrated Intel UHD 770. The RTX 4070 Ti SUPER finished in 37.22 seconds. If you have this CPU and integrated GPU, try **CPU** first. On another PC, compare the same folder and settings on each available device.

These times include diagnostic exports and come from one run per device. The Intel worker peaked at 3.09 GiB of shared GPU memory. The NVIDIA worker peaked at 7.39 GiB of dedicated GPU memory. The two memory types measure different resources.

## What changed

- The worker releases a spare segmentation session after a run of one image shape. Repeated changes in image dimensions can require another model load.
- The color correction stage reuses a bitmap of exact input colors and applies the mapping in place. A separate dense path handles highly varied images. No colors are quantized.
- Eligible CPU and Intel jobs can overlap segmentation with color correction, label reading and export. Work queues are bounded, exports remain ordered and low available memory can disable overlap. The CPU may trade additional RAM for throughput.
- Intel graphics uses DirectML for detection and the CPU for OCR. On discrete GPUs the **CPU for OCR** option can reduce graphics memory use at a cost in elapsed time.

See [validation](VALIDATION.md) for the separate release checks with diagnostics enabled. A single diagnostic run per device cannot establish a median speed improvement.
