# HopBox Infer

HopBox Infer measures the size, shape, colour and texture of individual hops in tray photos.
It reads sample labels and saves the results in a CSV file you can open in Excel.
Your photos stay on your PC.

**[Download the Windows installer](https://github.com/collinswakholi/hopbox-infer/releases/download/v1.0.3/HopBox-Infer-Setup-1.0.3.exe)** · [Portable ZIP](https://github.com/collinswakholi/hopbox-infer/releases/download/v1.0.3/HopBox-Infer-1.0.3-Windows.zip) · [What’s new in 1.0.3](docs/RELEASE_1.0.3.md)

![HopBox Infer walkthrough showing photo import, chart alignment, hop outlines, colour correction and CSV export](docs/images/hopbox-walkthrough.gif)

## Install on Windows

Close HopBox before upgrading. Run the installer and click **Install**.
For the portable version, extract the entire ZIP and open `HopBox-Infer.exe`.

- The app works offline on **64-bit Windows 10 or 11**.
- **Setup** requires .NET Framework 4.8 and 1.4 GB of free space.
- **Processing** runs on the CPU or a GPU with a DirectX 12 driver.

## Run your first folder

1. Click **Import folder** and choose a folder of tray photos.
2. Select a photo. Open **Chart** to check that the grid lines up with the colour patches.
   Use **Detections** to inspect the hop outlines.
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

**Continuing an older study?** Check your colour correction setting. The default is RPCC2.
For the previous CSV layout, choose
**Output → CSV column order → Original order**.

[User guide](desktop/README.md) · [Installation help](SECURITY_AND_STARTUP.md) · [Build from source](desktop/BUILD.md) · [Test results](desktop/VALIDATION.md)

By [Collins Wakholi](https://github.com/collinswakholi) · [AGPL-3.0-only](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
