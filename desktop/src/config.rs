use crate::calibration::Calibration;
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    Measure,
    Draw,
    Qr,
    Card,
    Skip,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Class {
    pub source: String,
    pub display: String,
    pub role: Role,
}
pub fn defaults() -> Vec<Class> {
    ["ColorCard", "HalfCones", "Hops", "QR"]
        .into_iter()
        .zip([Role::Card, Role::Draw, Role::Measure, Role::Qr])
        .map(|(name, role)| Class {
            source: name.into(),
            display: name.into(),
            role,
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct Settings {
    pub device: String,
    pub batch_size: usize,
    pub imgsz: usize,
    pub confidence: f32,
    pub method: String,
    pub gamma: bool,
    pub white_balance: bool,
    pub qr: String,
    pub ocr_cpu: bool,
    pub csv_order: CsvOrder,
    pub refine: bool,
    pub outlines: bool,
    pub model: Option<PathBuf>,
    pub classes: Vec<Class>,
    pub calibration: Option<Calibration>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CsvOrder {
    Original,
    Grouped,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            device: "auto".into(),
            batch_size: 1,
            imgsz: 2048,
            confidence: 0.58,
            method: "rpcc2".into(),
            gamma: true,
            white_balance: true,
            qr: "qr_ocr".into(),
            ocr_cpu: false,
            csv_order: CsvOrder::Original,
            refine: false,
            outlines: true,
            model: None,
            classes: defaults(),
            calibration: None,
        }
    }
}
impl Settings {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (640..=4096).contains(&self.imgsz) && self.imgsz.is_multiple_of(32),
            "Image size must be a multiple of 32 between 640 and 4096"
        );
        ensure!(
            [1, 2, 4, 8].contains(&self.batch_size) && (0.01..=0.99).contains(&self.confidence),
            "Check batch size and confidence"
        );
        ensure!(
            matches!(&*self.method, "ccm" | "rpcc2" | "rpcc3")
                && matches!(&*self.qr, "off" | "qr" | "qr_ocr"),
            "Unknown correction or QR mode"
        );
        if let Some(c) = &self.calibration {
            c.validate()?
        }
        ensure!(
            self.classes.iter().any(|c| c.role == Role::Measure),
            "Select at least one class to measure"
        );
        for role in [Role::Card, Role::Qr] {
            ensure!(
                self.classes.iter().filter(|c| c.role == role).count() <= 1,
                "Choose at most one QR and one chart class"
            )
        }
        ensure!(
            self.classes.iter().all(|c| !c.display.trim().is_empty()),
            "Enter a display name for each class"
        );
        Ok(())
    }
    pub fn graph(&self) -> PathBuf {
        self.model
            .clone()
            .unwrap_or_else(|| models().join("hops_fp32.onnx"))
    }
}

#[derive(Deserialize)]
pub struct Bundle {
    pub names: BTreeMap<usize, String>,
    pub stride: usize,
    pub sha256: String,
    pub task: String,
    pub normalization: String,
}
pub fn checksum(path: &Path) -> Result<String> {
    let mut file =
        fs::File::open(path).with_context(|| format!("Cannot open {}", path.display()))?;
    let mut hash = Sha256::new();
    std::io::copy(&mut file, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}
pub fn bundle(path: &Path) -> Result<Bundle> {
    let metadata = fs::read(path.with_extension("json"))
        .context("Choose an ONNX file with adjacent bundle JSON")?;
    let b: Bundle = serde_json::from_slice(&metadata)?;
    ensure!(
        b.task == "segment"
            && b.normalization == "RGB/255"
            && (1..=128).contains(&b.stride)
            && !b.names.is_empty()
            && b.names.keys().copied().eq(0..b.names.len()),
        "Invalid segmentation bundle"
    );
    ensure!(checksum(path)? == b.sha256, "Model checksum mismatch");
    Ok(b)
}
pub fn root() -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    let dir = exe.parent().unwrap();
    #[cfg(not(feature = "portable"))]
    if !dir.join("models/portable").is_dir()
        && !dir.join("portable.json").is_file()
        && !dir.join("onnxruntime.dll").is_file()
    {
        return Path::new(env!("CARGO_MANIFEST_DIR")).join("../app");
    }
    dir.to_owned()
}
pub fn model_files(model: &Path) -> Vec<PathBuf> {
    vec![
        model.to_owned(),
        model.with_extension("json"),
        models().join("best_assemble_fp32_1280.onnx"),
        models().join("best_assemble_fp32_1536.onnx"),
        models().join("ocr/craft.onnx"),
        models().join("ocr/english.onnx"),
        models().join("ocr/metadata.json"),
        models().join("qr/detect.prototxt"),
        models().join("qr/detect.caffemodel"),
        models().join("qr/sr.prototxt"),
        models().join("qr/sr.caffemodel"),
    ]
}
pub fn model_stamp(model: &Path) -> Result<Vec<(u64, std::time::SystemTime)>> {
    model_files(model)
        .iter()
        .map(|path| {
            let m =
                fs::metadata(path).with_context(|| format!("Missing model {}", path.display()))?;
            Ok((m.len(), m.modified()?))
        })
        .collect::<Result<Vec<_>>>()
}
pub fn models() -> PathBuf {
    root().join("models/portable")
}
pub fn state() -> PathBuf {
    std::env::var_os("HOPBOX_STATE_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("LOCALAPPDATA").unwrap_or_default())
                .join(concat!("HopBox-Infer-", env!("CARGO_PKG_VERSION")))
        })
        .join("desktop")
}
pub fn image_file(p: &Path) -> bool {
    matches!(
        p.extension()
            .unwrap_or_default()
            .to_ascii_lowercase()
            .to_str(),
        Some("jpg" | "jpeg" | "bmp" | "png" | "tif" | "tiff")
    )
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    #[default]
    Batch,
    Chart,
    Corrected,
    Detections,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job {
    #[serde(default)]
    pub mode: Mode,
    #[serde(default)]
    pub settings: Settings,
    pub photos: Vec<PathBuf>,
    pub output: PathBuf,
    #[serde(default)]
    pub trace: bool,
}
#[derive(Deserialize, Serialize, Debug)]
pub enum Command {
    Run(Box<Job>),
    Stop,
    Shutdown,
}
#[derive(Deserialize, Serialize, Debug)]
pub enum Event {
    Ready,
    Log(String),
    Progress(usize, usize, String),
    Preview {
        path: PathBuf,
        summary: String,
        patches: serde_json::Value,
    },
    Finished {
        ok: bool,
        message: String,
    },
}
