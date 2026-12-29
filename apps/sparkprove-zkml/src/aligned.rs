use std::fs::{File, OpenOptions};
use std::os::unix::io::AsRawFd;

pub const BENCH_LOCK_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../.benchmark.lock");

const LOCK_EX: i32 = 2;
const LOCK_UN: i32 = 8;

extern "C" {
    fn flock(fd: i32, operation: i32) -> i32;
}

pub struct BenchFlockGuard {
    file: File,
}

impl BenchFlockGuard {
    pub fn acquire() -> Self {
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(BENCH_LOCK_PATH)
            .expect("Failed to open .benchmark.lock");
        let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX) };
        assert_eq!(rc, 0, "flock(LOCK_EX) failed on .benchmark.lock");
        Self { file }
    }
}

impl Drop for BenchFlockGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = flock(self.file.as_raw_fd(), LOCK_UN);
        }
    }
}
