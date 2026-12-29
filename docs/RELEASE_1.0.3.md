# HopBox Infer 1.0.3

Measure tray photos in a native Windows desktop. This release brings the changes from the local 1.0.2 prototype into the public release line after 1.0.1.

- **More room for photos.** Focus view, resizable panels and collapsible settings keep the current preview visible. Filtering changes the list, while Run folders still processes every checked photo.
- **Faster folder processing.** HopBox can overlap detection, color correction, label reading and image export. It releases the extra segmentation model when image sizes stop alternating. The worker retains the original FP32 models.
- **Offline use.** The app no longer needs WebView2. Choose CPU, a compatible DirectML GPU or automatic selection. CPU OCR remains available to reduce graphics memory use.

**Choosing a device.** In the 170-photo release check the RTX 4070 Ti SUPER finished in 37 seconds, the Core i9-14900K in 417 seconds and the Intel UHD 770 in 727 seconds. On this PC the CPU was faster than integrated graphics. Results depend on the computer and photos.

Close HopBox before upgrading. Check your model and settings on the first run. This version uses a separate preferences folder. RPCC2 and grouped columns remain the defaults. Physical measurements and GrabCut remain optional. Original CSV column order is available under Output.

See the [user guide](../desktop/README.md), [scientific validation](../desktop/VALIDATION.md) and [performance results](../desktop/PERFORMANCE.md).
