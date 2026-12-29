# HopBox Infer

Measure the size, shape, colour and texture of hops from HopBox tray photos.
The app reads sample labels and saves a table you can open in Excel.
Your photos stay on your PC.

**[Download the Windows installer](https://github.com/collinswakholi/hopbox-infer/releases/download/v1.0.1/HopBox-Infer-Setup-1.0.1.exe)** · [Portable ZIP](https://github.com/collinswakholi/hopbox-infer/releases/download/v1.0.1/HopBox-Infer-1.0.1-Windows.zip) · [What’s new in 1.0.1](docs/RELEASE_1.0.1.md)

## Install on Windows

Use the **installer** for most PCs. Close HopBox if it’s already open,
run the downloaded file and click **Install**. For a portable copy, extract
the whole ZIP and open `HopBox-Infer.exe`.

You’ll need 64-bit Windows 10 or 11 and Microsoft Edge WebView2 Runtime.
Setup uses .NET Framework 4.8 and needs 1.4 GB of free space.
The app works offline. A graphics card is optional.

## Run your first folder

1. Click **Import folder** and choose a folder of tray photos.
2. Select a photo. Use **Detections** to check the hop outlines and **Chart**
   to check that the colour chart is visible.
3. Under **Output**, choose an empty folder for the results.
4. Click **Run folders**. Follow progress in **Activity**.

## Find your results

Open the results folder, then the folder named after your photos.
**`Features.csv`** contains one row per measured hop. Check the sample labels
and the images in **`Image_Predictions`** before comparing results.

**Need measurements in millimetres?** Open **Physical measurements** and
enter the size of one coloured patch on your chart, excluding the gaps.
The app uses at least 12 valid patches by default. If it can’t calculate a
reliable scale, it keeps the pixel measurements and leaves the metric cells blank.

**Continuing an older study?** Check your colour correction setting. Version
1.0.1 defaults to RPCC2. For the previous CSV layout, choose
**Output → CSV column order → Original order**.

[User guide](desktop/README.md) · [Installation help](SECURITY_AND_STARTUP.md) · [Build from source](desktop/README.md#build-from-the-repository) · [Test results](desktop/VALIDATION.md)

By [Collins Wakholi](https://github.com/collinswakholi) · [AGPL-3.0-only](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
