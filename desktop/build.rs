fn main() {
    let icon = "../app/hopbox/static/branding/hopbox.ico";
    println!("cargo:rerun-if-changed={icon}");
    tauri_winres::WindowsResource::new()
        .set("ProductName", "HopBox Infer")
        .set("FileDescription", "HopBox Infer")
        .set("OriginalFilename", "HopBox-Infer.exe")
        .set_icon(icon)
        .compile()
        .expect("Embed Windows version and icon");
}
