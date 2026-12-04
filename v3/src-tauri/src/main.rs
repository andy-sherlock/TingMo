#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

#[cfg(unix)]
use std::os::unix::process::CommandExt;
#[cfg(windows)]
use std::os::windows::process::CommandExt;

use tauri::{Manager, Runtime, WebviewUrl, WebviewWindowBuilder};

struct BackendState {
    child: Arc<Mutex<Option<Child>>>,
}

fn project_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("src-tauri must live under v3")
        .to_path_buf()
}

fn find_port(start: u16) -> u16 {
    for port in start..start + 100 {
        if TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
    start
}

fn wait_for_health(port: u16, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    let io_timeout = Duration::from_secs(2);
    while Instant::now() < deadline {
        if let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) {
            let _ = stream.set_read_timeout(Some(io_timeout));
            let _ = stream.set_write_timeout(Some(io_timeout));
            let request =
                b"GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
            if stream.write_all(request).is_ok() {
                let mut response = String::new();
                if stream.read_to_string(&mut response).is_ok() && response.contains("200 OK") {
                    return true;
                }
            }
        }
        std::thread::sleep(Duration::from_millis(150));
    }
    false
}

fn spawn_backend(resource_dir: Option<&Path>, port: u16) -> std::io::Result<Child> {
    let name = if cfg!(windows) {
        "tingmo-backend.exe"
    } else {
        "tingmo-backend"
    };
    let bundled = resource_dir.map(|dir| (dir, dir.join("backend-dist").join(name)));
    let mut command = if let Some((dir, backend)) = bundled.filter(|(_, exe)| exe.is_file()) {
        let mut command = Command::new(backend);
        command.current_dir(dir);
        let bin = dir.join("bin");
        if bin.is_dir() {
            command.env("VSUB_BUNDLED_BIN_DIR", bin);
        }
        // 正式窗口可能没有控制台，给 Python 日志提供可写的标准输出和错误流。
        #[cfg(windows)]
        command.stdout(Stdio::null()).stderr(Stdio::null());
        command
    } else {
        let root = project_root();
        let python = if cfg!(windows) {
            root.join(".venv/Scripts/python.exe")
        } else {
            root.join(".venv/bin/python")
        };
        let mut command = Command::new(python);
        command
            .arg("-m")
            .arg("backend.main")
            .current_dir(root)
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());
        command
    };
    command
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .arg("--no-reload")
        .env("VSUB_PORT", port.to_string());
    #[cfg(unix)]
    {
        command.process_group(0);
    }
    #[cfg(windows)]
    command.creation_flags(0x08000000);
    command.spawn()
}

fn kill_backend(state: &BackendState) {
    if let Ok(mut guard) = state.child.lock() {
        if let Some(mut child) = guard.take() {
            terminate_backend(&mut child);
            let _ = child.wait();
        }
    }
}

#[cfg(unix)]
fn terminate_backend(child: &mut Child) {
    let pgid = child.id() as i32;
    unsafe {
        let _ = libc::kill(-pgid, libc::SIGTERM);
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if child.try_wait().ok().flatten().is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    unsafe {
        let _ = libc::kill(-pgid, libc::SIGKILL);
    }
}

#[cfg(windows)]
fn terminate_backend(child: &mut Child) {
    let status = Command::new("taskkill")
        .args(["/PID", &child.id().to_string(), "/T", "/F"])
        .creation_flags(0x08000000)
        .status();
    if !status.is_ok_and(|result| result.success()) {
        let _ = child.kill();
    }
}

#[cfg(not(any(unix, windows)))]
fn terminate_backend(child: &mut Child) {
    let _ = child.kill();
}

fn show_startup_error<R: Runtime>(manager: &impl Manager<R>) -> tauri::Result<()> {
    WebviewWindowBuilder::new(
        manager,
        "startup-error",
        WebviewUrl::App("desktop-startup-error.html".into()),
    )
    .title("听墨启动失败")
    .inner_size(720.0, 460.0)
    .build()?;
    Ok(())
}

fn main() {
    let backend_child = Arc::new(Mutex::new(None));
    let state = BackendState {
        child: backend_child.clone(),
    };
    let signal_child = backend_child.clone();
    ctrlc::set_handler(move || {
        let state = BackendState {
            child: signal_child.clone(),
        };
        kill_backend(&state);
        std::process::exit(130);
    })
    .expect("failed to install desktop shutdown signal handler");

    let app = tauri::Builder::default()
        .manage(state)
        .setup(move |app| {
            let port = find_port(8766);
            let resources = app.path().resource_dir().ok();
            match spawn_backend(resources.as_deref(), port) {
                Ok(child) => {
                    *backend_child.lock().expect("backend mutex poisoned") = Some(child);
                }
                Err(err) => {
                    eprintln!("failed to start Python backend: {err}");
                    show_startup_error(app)?;
                    return Ok(());
                }
            }

            if wait_for_health(port, Duration::from_secs(30)) {
                let url = url::Url::parse(&format!("http://127.0.0.1:{port}"))?;
                WebviewWindowBuilder::new(app, "main", WebviewUrl::External(url))
                    .title("听墨 · TingMo")
                    .inner_size(1100.0, 620.0)
                    .min_inner_size(800.0, 560.0)
                    .disable_drag_drop_handler()
                    .on_navigation(move |nav_url| {
                        nav_url.scheme() == "http"
                            && nav_url.host_str() == Some("127.0.0.1")
                            && nav_url.port() == Some(port)
                    })
                    .build()?;
            } else {
                show_startup_error(app)?;
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            if matches!(event, tauri::WindowEvent::CloseRequested { .. }) {
                let state = window.state::<BackendState>();
                kill_backend(&state);
            }
        })
        .build(tauri::generate_context!())
        .expect("failed to build Video Subber desktop shell");

    app.run(|app_handle, event| {
        if matches!(
            event,
            tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit
        ) {
            let state = app_handle.state::<BackendState>();
            kill_backend(&state);
        }
    });
}
