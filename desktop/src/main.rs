#![windows_subsystem = "windows"]
mod plots;
mod ui;
mod workspace;
use anyhow::{bail, Result};
use hopbox_desktop::{config::*, pipeline::Worker, runtime};
use std::{
    fs,
    io::{self, BufRead, Write},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    thread,
};
fn main() {
    if let Err(e) = start() {
        eprintln!("{e:#}");
        if std::env::args_os().len() == 1 {
            rfd::MessageDialog::new()
                .set_title("HopBox Infer")
                .set_description(format!("{e:#}"))
                .show();
        }
        std::process::exit(1)
    }
}
fn start() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    match args.get(1).and_then(|s| s.to_str()) {
        Some("--worker") => worker(),
        Some("--job") if args.len() == 3 => {
            runtime::init()?;
            let job: Job = serde_json::from_slice(&fs::read(&args[2])?)?;
            let result = Worker::default().run(job, &AtomicBool::new(false), emit)?;
            emit(Event::Finished {
                ok: true,
                message: result,
            });
            Ok(())
        }
        Some("--diagnose") => {
            runtime::init()?;
            let info = format!(
                "HopBox Infer {} · OpenCV {} · {:?} · {}",
                env!("CARGO_PKG_VERSION"),
                opencv::core::get_version_string()?,
                runtime::adapters(),
                bundle(&models().join("hops_fp32.onnx"))?.sha256
            );
            if let Some(path) = args.get(2) {
                fs::write(path, info)?
            } else {
                println!("{info}")
            }
            Ok(())
        }
        Some("--gpu-generic") => {
            std::env::set_var("HOPBOX_DML_GENERIC", "1");
            ui::run(false)
        }
        Some("--cpu") => ui::run(true),
        None => ui::run(false),
        _ => bail!("Expected --cpu, --gpu-generic, --worker, --job request.json or --diagnose"),
    }
}
fn emit(e: Event) {
    let mut out = io::stdout().lock();
    if serde_json::to_writer(&mut out, &e).is_err()
        || out.write_all(b"\n").and_then(|_| out.flush()).is_err()
    {
        std::process::exit(1)
    }
}
fn worker() -> Result<()> {
    runtime::init()?;
    let (tx, rx) = mpsc::channel();
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    thread::spawn(move || {
        for line in io::stdin().lock().lines().map_while(Result::ok) {
            match serde_json::from_str(&line) {
                Ok(Command::Run(job)) => {
                    flag.store(false, Ordering::Release);
                    if tx.send(job).is_err() {
                        break;
                    }
                }
                Ok(Command::Stop) => flag.store(true, Ordering::Release),
                _ => break,
            }
        }
        flag.store(true, Ordering::Release);
    });
    let mut worker = Worker::default();
    emit(Event::Ready);
    loop {
        let job = match rx.recv_timeout(std::time::Duration::from_secs(2)) {
            Ok(job) => job,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                worker.idle();
                let Ok(job) = rx.recv() else { break };
                job
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        #[cfg(feature = "ui-check")]
        if std::env::var("HOPBOX_TRIAL").as_deref() == Ok("restart") && job.settings.device != "cpu"
        {
            std::process::exit(23);
        }
        let result = worker.run(*job, &stop, emit);
        emit(Event::Finished {
            ok: result.is_ok(),
            message: result.unwrap_or_else(|e| format!("{e:#}")),
        });
    }
    Ok(())
}
