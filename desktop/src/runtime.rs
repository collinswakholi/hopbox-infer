use crate::config::root;
use anyhow::{bail, ensure, Context, Result};
use opencv::{
    core::{self, Size, Vector},
    imgcodecs, imgproc,
    prelude::*,
};
use ort::{ep::ExecutionProvider, session::Session, AsPointer};
use std::{ffi::CString, path::Path};
use windows::Win32::Graphics::Dxgi::*;

pub fn init() -> Result<()> {
    let dir = root();
    let runtime = dir.join("onnxruntime.dll");
    #[cfg(not(feature = "portable"))]
    let runtime = if !runtime.is_file() && !dir.join("portable.json").is_file() {
        dir.join("../.build-env/Lib/site-packages/onnxruntime/capi/onnxruntime.dll")
    } else {
        runtime
    };
    ort::init_from(runtime)?.with_telemetry(false).commit();
    let n = std::thread::available_parallelism().map_or(1, |n| n.get());
    core::set_num_threads(n.min(8) as i32)?;
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(n.min(16))
        .build_global();
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
pub struct Adapter {
    pub id: String,
    pub name: String,
    pub generic: bool,
    pub discrete: bool,
}
pub fn adapters() -> Vec<Adapter> {
    let mut out = Vec::new();
    // The DirectML index is the DXGI enumeration index, even when sorted in the UI.
    unsafe {
        if let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() {
            for i in 0..32 {
                let Ok(a) = factory.EnumAdapters1(i) else {
                    break;
                };
                let Ok(d) = a.GetDesc1() else { continue };
                if d.Flags & 2 != 0 {
                    continue;
                }
                let n = d.Description.iter().position(|&c| c == 0).unwrap_or(128);
                out.push(Adapter {
                    id: format!("dml:{i}"),
                    name: String::from_utf16_lossy(&d.Description[..n]),
                    generic: d.VendorId == 0x8086
                        || std::env::var("HOPBOX_DML_GENERIC").as_deref() == Ok("1"),
                    discrete: d.DedicatedVideoMemory >= 512 * 1024 * 1024,
                });
            }
        }
    }
    out.sort_by_key(|a| !a.discrete);
    out.push(cpu());
    out
}
/// Local DXGI budget remaining for this process. Unknown budgets are
/// unsuitable for starting the optional memory-intensive OCR sessions.
pub fn remaining_vram(a: &Adapter) -> Option<u64> {
    use windows::core::Interface;
    let id = a.id.strip_prefix("dml:")?.parse().ok()?;
    unsafe {
        let factory = CreateDXGIFactory1::<IDXGIFactory1>().ok()?;
        let gpu: IDXGIAdapter3 = factory.EnumAdapters1(id).ok()?.cast().ok()?;
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        gpu.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info)
            .ok()?;
        Some(info.Budget.saturating_sub(info.CurrentUsage))
    }
}
pub struct StageTimer(Option<std::time::Instant>);
impl StageTimer {
    pub fn start() -> Self {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *ENABLED.get_or_init(|| std::env::var_os("HOPBOX_TIMINGS").is_some());
        Self(enabled.then(std::time::Instant::now))
    }
    pub fn record(&mut self, stage: &str) {
        if let Some(start) = &mut self.0 {
            eprintln!("stage {stage} {:.6}", start.elapsed().as_secs_f64());
            *start = std::time::Instant::now();
        }
    }
}

pub(crate) fn available_cpus() -> usize {
    use windows::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};
    let total = std::thread::available_parallelism().map_or(1, |n| n.get());
    let (mut allowed, mut system) = (0, 0);
    // Windows may report the entire machine even for a worker pinned
    // to a smaller set. Both output pointers are live during this call.
    let result = unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut allowed, &mut system) };
    if result.is_ok() && allowed != 0 {
        total.min(allowed.count_ones() as usize)
    } else {
        total
    }
}

pub(crate) fn working_budget() -> Option<u64> {
    #[cfg(feature = "ui-check")]
    if std::env::var("HOPBOX_FAULT").as_deref() == Ok("budget") {
        return Some(250 << 20);
    }
    use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut mem = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    if unsafe { GlobalMemoryStatusEx(&mut mem) }.is_err() {
        return None;
    }
    Some(mem.ullAvailPhys.saturating_sub(1024 * 1024 * 1024))
}

pub fn memory_available(bytes: u64) -> bool {
    working_budget().is_some_and(|budget| budget >= bytes)
}

pub fn batch_limit(a: &Adapter, size: usize, requested: usize) -> usize {
    // Reserve working space for a decoded frame, its corrected copy, and
    // host services. Retry splitting still handles unexpected ORT failures.
    let available = working_budget().unwrap_or(u64::MAX);
    let per_image = 128 * 1024 * 1024 + (size * size) as u64 * if a.discrete { 32 } else { 256 };
    let mut n = requested;
    while n > 1 && n as u64 * per_image > available {
        n /= 2
    }
    n
}
pub fn cpu() -> Adapter {
    Adapter {
        id: "cpu".into(),
        name: "CPU".into(),
        generic: false,
        discrete: false,
    }
}
pub fn select(device: &str) -> Result<Adapter> {
    if device == "cpu" {
        return Ok(cpu());
    }
    adapters()
        .into_iter()
        .find(|a| device == "auto" || device == a.id)
        .context("Selected device unavailable")
}
pub fn oom(e: &anyhow::Error) -> bool {
    let s = format!("{e:#}").to_lowercase();
    [
        "out of memory",
        "bad_alloc",
        "bad allocation",
        "insufficient memory",
        "0x8007000e",
        "not enough memory",
        "failed to allocate",
        "unable to allocate",
        "e_outofmemory",
    ]
    .iter()
    .any(|t| s.contains(t))
}
pub fn session(path: &Path, a: &Adapter, shape: Option<[usize; 3]>) -> Result<Session> {
    build_session(path, a, shape, None)
}

// Small recurrent line tensors do not amortize GPU transfers or a large
// thread pool. Keep CRAFT on the selected provider.
pub fn line_session(path: &Path) -> Result<Session> {
    build_session(path, &cpu(), None, Some(2))
}

fn build_session(
    path: &Path,
    a: &Adapter,
    shape: Option<[usize; 3]>,
    limit: Option<usize>,
) -> Result<Session> {
    #[cfg(feature = "ui-check")]
    match std::env::var("HOPBOX_FAULT").as_deref() {
        Ok("adapter") if a.discrete && shape.is_some() => bail!("Test adapter out of memory"),
        Ok("batch") if shape.is_some_and(|s| s[0] > 1) => bail!("Test batch out of memory"),
        _ => {}
    }
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads = std::env::var("HOPBOX_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(24usize)
        .clamp(1, cores);
    // Plan tensor lifetimes for one bounded, fixed segmentation shape.
    // Leave the CPU arena off so changing models or batch sizes cannot
    // accumulate reserved blocks. DirectML and variable OCR stay unchanged.
    let cpu_fixed = a.id == "cpu"
        && shape.is_some_and(|[batch, h, w]| batch == 1 && w.max(h) <= 2048)
        && memory_available(3 << 30);
    let mut b = Session::builder()?
        .with_intra_threads(if let Some(n) = limit {
            threads.min(n)
        } else if a.id == "cpu" || a.generic {
            threads
        } else {
            cores.min(4)
        })
        .map_err(|e| anyhow::anyhow!(e.to_string()))?
        .with_parallel_execution(false)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?
        .with_memory_pattern(cpu_fixed)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?
        .with_intra_op_spinning(false)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    if let Some(dir) = std::env::var_os("HOPBOX_PROFILE_DIR") {
        let prefix = Path::new(&dir).join(path.file_stem().context("Model name")?);
        b = b
            .with_profiling(prefix)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    }
    if let Some(dims) = shape {
        for (name, d) in ["batch", "height", "width"].into_iter().zip(dims) {
            b = b
                .with_dimension_override(name, d as i64)
                .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        }
    }
    if let Some(id) = a.id.strip_prefix("dml:") {
        if a.generic {
            // The high-level binding does not expose disable_metacommands. Keep
            // both option buffers alive until ORT has copied them.
            let idx = CString::new(id)?;
            let keys = [c"device_id".as_ptr(), c"disable_metacommands".as_ptr()];
            let vals = [idx.as_ptr(), c"true".as_ptr()];
            unsafe {
                ort::Error::result_from_status(
                    (ort::api().SessionOptionsAppendExecutionProvider)(
                        b.ptr_mut(),
                        c"DML".as_ptr(),
                        keys.as_ptr(),
                        vals.as_ptr(),
                        2,
                    ),
                )?;
            }
        } else {
            ort::ep::DirectML::default()
                .with_device_id(id.parse()?)
                .register(&mut b)?;
        }
    } else {
        ort::ep::CPU::default()
            .with_arena_allocator(false)
            .register(&mut b)?;
    }
    b.commit_from_file(path)
        .with_context(|| format!("Loading {} on {}", path.display(), a.name))
}

pub fn read(path: &Path) -> Result<Mat> {
    let mut timer = StageTimer::start();
    let bytes = std::fs::read(path)?;
    timer.record("file_read");
    let img = imgcodecs::imdecode(&Mat::from_slice(&bytes)?, imgcodecs::IMREAD_COLOR)?;
    timer.record("decode");
    ensure!(!img.empty(), "Unreadable photo {}", path.display());
    Ok(img)
}
pub fn resize(img: &Mat, w: usize, h: usize, method: i32) -> Result<Mat> {
    let mut out = Mat::default();
    imgproc::resize(img, &mut out, Size::new(w as _, h as _), 0., 0., method)?;
    Ok(out)
}
pub fn jpeg(img: &Mat, path: &Path, preview: bool) -> Result<()> {
    #[cfg(feature = "ui-check")]
    if !preview
        && std::env::var("HOPBOX_FAULT").as_deref() == Ok("writer")
        && path
            .components()
            .any(|c| c.as_os_str() == "Image_Predictions")
    {
        bail!("Test disk full while saving {}", path.display());
    }
    let mut buf = Vector::new();
    let size = img.cols().max(img.rows()) as f64;
    let view;
    let image = if preview && size > 1920. {
        view = resize(
            img,
            (img.cols() as f64 * 1920. / size) as usize,
            (img.rows() as f64 * 1920. / size) as usize,
            imgproc::INTER_AREA,
        )?;
        &view
    } else {
        img
    };
    if !imgcodecs::imencode(
        ".jpg",
        image,
        &mut buf,
        &Vector::from_slice(&[
            imgcodecs::IMWRITE_JPEG_QUALITY,
            if preview { 88 } else { 95 },
        ]),
    )? {
        bail!("JPEG encode failed")
    }
    std::fs::write(path, buf.as_slice()).with_context(|| format!("Saving {}", path.display()))
}
