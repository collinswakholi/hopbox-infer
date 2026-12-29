use super::*;
use webview2_com::{
    CallDevToolsProtocolMethodCompletedHandler, CapturePreviewCompletedHandler,
    Microsoft::Web::WebView2::Win32::COREWEBVIEW2_CAPTURE_PREVIEW_IMAGE_FORMAT_PNG,
};
use windows::{core::HSTRING, Win32::UI::Shell::SHCreateStreamOnFileEx};
use wry::WebViewExtWindows;

pub fn attach(builder: WebViewBuilder<'_>, proxy: EventLoopProxy<Signal>) -> WebViewBuilder<'_> {
    if std::env::var_os("HOPBOX_CHECK_PNG").is_none() {
        return builder;
    }
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("Data/119CANON");
    let deadline = proxy.clone();
    let output =
        PathBuf::from(std::env::var_os("HOPBOX_CHECK_PNG").unwrap()).with_extension("results");
    thread::spawn(move || {
        thread::sleep(std::time::Duration::from_secs(75));
        let _ = deadline.send_event(Signal::Close);
    });
    builder
        .with_initialization_script(format!(
            "window.checkFolder={}; window.checkOutput={}; \
             window.addEventListener('error',e=>window.ipc.postMessage(String(e.message)));",
            json!(path),
            json!(output)
        ))
        .with_ipc_handler(move |r| {
            let _ = proxy.send_event(Signal::Check(r.into_body()));
        })
}
pub fn receive(
    window: &tao::window::Window,
    view: &wry::WebView,
    proxy: &EventLoopProxy<Signal>,
    message: String,
) {
    eprintln!("{message}");
    if message == "escape" {
        // Native pickers require trusted input. Target just this test WebView.
        unsafe {
            let core = view.controller().CoreWebView2().unwrap();
            for event in ["rawKeyDown", "keyUp"] {
                let params =
                    json!({"type":event,"key":"Escape","code":"Escape","windowsVirtualKeyCode":27});
                let done =
                    CallDevToolsProtocolMethodCompletedHandler::create(Box::new(|status, _| {
                        status
                    }));
                core.CallDevToolsProtocolMethod(
                    &HSTRING::from("Input.dispatchKeyEvent"),
                    &HSTRING::from(params.to_string()),
                    &done,
                )
                .unwrap();
            }
        }
        return;
    }
    if message == "compact" || message == "restore" {
        let size = if message == "compact" {
            LogicalSize::new(950., 650.)
        } else {
            LogicalSize::new(1400., 900.)
        };
        window.set_inner_size(size);
        return;
    }
    if message == "captured" {
        let _ = view.evaluate_script("window.dispatchEvent(new Event('captured'))");
        return;
    }
    let mut path = PathBuf::from(std::env::var_os("HOPBOX_CHECK_PNG").unwrap());
    let finish = match message.as_str() {
        "capture" => true,
        "home" | "library" | "narrow" | "choices" | "calibration" | "minimum" | "refined"
        | "collapsed" => {
            path.set_extension(format!("{message}.png"));
            false
        }
        _ => return,
    };
    let file = HSTRING::from(path.as_os_str());
    let done = proxy.clone();
    unsafe {
        let stream = SHCreateStreamOnFileEx(&file, 0x1011, 0, true, None).unwrap();
        let code = CapturePreviewCompletedHandler::create(Box::new(move |result| {
            eprintln!("Capture {result:?}");
            let _ = done.send_event(if finish {
                Signal::Close
            } else {
                Signal::Check("captured".into())
            });
            Ok(())
        }));
        view.controller()
            .CoreWebView2()
            .unwrap()
            .CapturePreview(
                COREWEBVIEW2_CAPTURE_PREVIEW_IMAGE_FORMAT_PNG,
                &stream,
                &code,
            )
            .unwrap();
    }
}
