//! Streaming export. Calculation order stays independent of presentation order.
use crate::{
    config::{CsvOrder, Settings},
    features,
};
use anyhow::{ensure, Result};
use std::{fs::File, path::Path};

#[derive(Ord, PartialOrd, Eq, PartialEq)]
enum Group {
    Identity,
    Metric,
    Pixels,
    Box,
    Shape,
    Moments,
    Color,
    Entropy,
    Cooccurrence,
    LocalPatterns,
    Correction,
    Calibration,
    Scale,
    Patch,
}

fn category(name: &str) -> Group {
    match name {
        "Image_name" | "ID" | "Class" | "QR_info" => Group::Identity,
        s if s.starts_with("RP_") && (s.ends_with("_mm") || s.ends_with("_mm2")) => Group::Metric,
        "RP_Aspect_ratio" | "RP_Extent" | "RP_Solidity" | "RP_Orientation" => Group::Shape,
        s if s.starts_with("RP_BB_") => Group::Box,
        s if s.starts_with("RP_Hu_") => Group::Moments,
        s if s.starts_with("RP_") => Group::Pixels,
        s if s.contains("_Color_") => Group::Color,
        s if s.contains("_Entropy_") => Group::Entropy,
        s if s.contains("_GLCM_") => Group::Cooccurrence,
        s if s.contains("_LBP_") => Group::LocalPatterns,
        s if s.starts_with("CC_") => Group::Correction,
        s if s.starts_with("Calibration_") => Group::Calibration,
        s if s.starts_with("mm_per_px") => Group::Scale,
        _ => Group::Patch,
    }
}

pub struct Table {
    writer: csv::Writer<File>,
    columns: Vec<usize>,
    count: usize,
}
impl Table {
    pub fn create(dir: &Path, settings: &Settings) -> Result<Self> {
        let header = features::header(settings);
        let mut columns: Vec<_> = (0..header.len()).collect();
        if settings.csv_order == CsvOrder::Grouped {
            // Stable sort preserves B, G, R order and numeric bin ordering.
            columns.sort_by_cached_key(|&i| category(&header[i]));
        }
        let writer = csv::WriterBuilder::new()
            .terminator(csv::Terminator::CRLF)
            .from_path(dir.join("Features.csv"))?;
        let mut table = Self {
            writer,
            columns,
            count: 0,
        };
        table.write(&header)?;
        Ok(table)
    }
    fn write(&mut self, row: &[String]) -> Result<()> {
        ensure!(
            row.len() == self.columns.len(),
            "Feature count differs from header"
        );
        self.writer
            .write_record(self.columns.iter().map(|&i| &row[i]))?;
        Ok(())
    }
    pub fn append(&mut self, rows: &[Vec<String>]) -> Result<()> {
        for row in rows {
            self.write(row)?;
        }
        self.count += rows.len();
        Ok(())
    }
    pub fn finish(mut self) -> Result<usize> {
        self.writer.flush()?;
        self.writer.get_ref().sync_all()?;
        Ok(self.count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Class, Role};
    #[test]
    fn grouped_export_preserves_values_and_numeric_bin_order() -> Result<()> {
        for calibrated in [false, true] {
            let mut settings = Settings {
                csv_order: CsvOrder::Grouped,
                ..Default::default()
            };
            if calibrated {
                settings.calibration = Some(serde_json::from_str(r#"{"width_mm":10}"#)?);
                settings.classes.push(Class {
                    source: "Fruit".into(),
                    display: "Fruit".into(),
                    role: Role::Measure,
                });
            }
            let original = features::header(&settings);
            let dir = tempfile::tempdir()?;
            let mut table = Table::create(dir.path(), &settings)?;
            let values: Vec<_> = original.iter().map(|col| format!("value, {col}")).collect();
            table.append(&[values])?;
            assert_eq!(table.finish()?, 1);
            let mut csv = csv::Reader::from_path(dir.path().join("Features.csv"))?;
            let headers = csv.headers()?.clone();
            let line = csv.records().next().unwrap()?;
            assert_eq!(headers.len(), if calibrated { 144 } else { 118 });
            for col in original {
                let i = headers.iter().position(|key| key == col).unwrap();
                assert_eq!(line[i], format!("value, {col}"));
            }
            let at = |key: &str| headers.iter().position(|col| col == key).unwrap();
            assert_eq!(at("RP_Area"), if calibrated { 13 } else { 3 });
            assert_eq!(at("Red_Color_Mean"), at("Blue_Color_Mean") + 10);
            assert_eq!(at("Red_LBP_15"), at("Blue_LBP_0") + 47);
            assert!(at("Red_GLCM_ASM") < at("Blue_LBP_0"));
        }
        Ok(())
    }
}
