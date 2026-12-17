//! gpuemu-common: Shared types, protocols, and configuration for gpuemu.
//!
//! This crate provides the core types used across the gpuemu daemon, CLI, and clients.

pub mod calibration;
pub mod config;
pub mod protocol;
pub mod replay;
pub mod rng;
pub mod types;

pub use config::{ExecutionMode, GpuemuConfig, OpConfig, ValidationConfig};
pub use protocol::{
    ErrorCode, MinimizeStrategy, Request, Response, TestCaseData, PROTOCOL_VERSION,
};
pub use rng::SeededRng;
pub use types::{
    BaselineComparison, DType, FailureKind, FuzzConfig, LayoutType, ReproductionInfo, ShapeOptions,
    TensorData, ValidationFailure, ValidationResult,
};

/// Environment variable that overrides the daemon socket path.
pub const SOCKET_ENV: &str = "GPUEMU_SOCKET";

/// Default socket path for the daemon: `$GPUEMU_SOCKET` if it is set and
/// non-empty, otherwise `~/.gpuemu/gpuemu.sock`. The daemon, the CLI and the
/// Python client all resolve the path this way.
pub fn default_socket_path() -> std::path::PathBuf {
    socket_path_from(std::env::var_os(SOCKET_ENV), dirs::home_dir())
}

fn socket_path_from(
    env: Option<std::ffi::OsString>,
    home: Option<std::path::PathBuf>,
) -> std::path::PathBuf {
    match env {
        Some(p) if !p.is_empty() => std::path::PathBuf::from(p),
        _ => home
            .unwrap_or_else(|| std::path::PathBuf::from("."))
            .join(".gpuemu")
            .join("gpuemu.sock"),
    }
}

/// Default database path for sled.
pub fn default_db_path() -> std::path::PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join(".gpuemu")
        .join("db")
}

/// Default log directory.
pub fn default_log_path() -> std::path::PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join(".gpuemu")
        .join("logs")
}

/// Ensure the gpuemu home directory exists.
pub fn ensure_gpuemu_dir() -> std::io::Result<std::path::PathBuf> {
    let gpuemu_dir = dirs::home_dir()
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join(".gpuemu");
    std::fs::create_dir_all(&gpuemu_dir)?;
    Ok(gpuemu_dir)
}

/// Package version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod socket_path_tests {
    use super::socket_path_from;
    use std::path::PathBuf;

    #[test]
    fn env_override_wins() {
        let p = socket_path_from(Some("/tmp/g.sock".into()), Some(PathBuf::from("/h")));
        assert_eq!(p, PathBuf::from("/tmp/g.sock"));
    }

    #[test]
    fn empty_env_falls_back_to_home() {
        let p = socket_path_from(Some("".into()), Some(PathBuf::from("/h")));
        assert_eq!(p, PathBuf::from("/h/.gpuemu/gpuemu.sock"));
        let p = socket_path_from(None, Some(PathBuf::from("/h")));
        assert_eq!(p, PathBuf::from("/h/.gpuemu/gpuemu.sock"));
    }
}
