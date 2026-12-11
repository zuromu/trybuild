use crate::error::Result;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, SystemTime};

static LOCK: Mutex<()> = Mutex::new(());
static TOKEN: AtomicU64 = AtomicU64::new(0);

// A lock older than this is considered abandoned. The holder refreshes the
// mtime every HEARTBEAT, so this tolerates several missed beats before another
// test takes the lock over.
const STALE_AFTER: Duration = Duration::from_secs(10);
const HEARTBEAT: Duration = Duration::from_millis(500);

pub(crate) struct Lock {
    intraprocess_guard: Guard,
    lockfile: FileLock,
}

// High-quality lock to coordinate different #[test] functions within the *same*
// integration test crate.
enum Guard {
    NotLocked,
    Locked(#[allow(dead_code)] MutexGuard<'static, ()>),
}

// Best-effort filesystem lock to coordinate different #[test] functions across
// *different* integration tests.
enum FileLock {
    NotLocked,
    Locked {
        path: PathBuf,
        token: String,
        done: Arc<AtomicBool>,
    },
}

impl Lock {
    pub fn acquire(path: impl AsRef<Path>) -> Result<Self> {
        Ok(Lock {
            intraprocess_guard: Guard::acquire(),
            lockfile: FileLock::acquire(path)?,
        })
    }
}

impl Guard {
    fn acquire() -> Self {
        Guard::Locked(LOCK.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

impl FileLock {
    fn acquire(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_owned();
        let Some((lockfile, token)) = create(&path) else {
            return Ok(FileLock::NotLocked);
        };
        let done = Arc::new(AtomicBool::new(false));
        let thread = thread::Builder::new().name("trybuild-flock".to_owned());
        thread.spawn({
            let done = Arc::clone(&done);
            move || heartbeat(lockfile, done)
        })?;
        Ok(FileLock::Locked { path, token, done })
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        let Lock {
            intraprocess_guard,
            lockfile,
        } = self;
        // Unlock file lock first.
        *lockfile = FileLock::NotLocked;
        *intraprocess_guard = Guard::NotLocked;
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        match self {
            FileLock::NotLocked => {}
            FileLock::Locked { path, token, done } => {
                done.store(true, Ordering::Release);
                // The lock may have been taken over while we were running (if
                // our heartbeat was delayed). Only delete it if it is still
                // ours, or we would release somebody else's lock.
                if fs::read_to_string(&*path).is_ok_and(|owner| owner == *token) {
                    let _ = fs::remove_file(&*path);
                }
            }
        }
    }
}

fn new_token() -> String {
    format!(
        "{}-{}",
        process::id(),
        TOKEN.fetch_add(1, Ordering::Relaxed)
    )
}

fn create(path: &Path) -> Option<(File, String)> {
    loop {
        let token = new_token();
        match OpenOptions::new().write(true).create_new(true).open(path) {
            // Acquired lock by creating lockfile.
            Ok(mut lockfile) => {
                lockfile.write_all(token.as_bytes()).ok()?;
                return Some((lockfile, token));
            }
            Err(io_error) => match io_error.kind() {
                // Lock is already held by another test.
                io::ErrorKind::AlreadyExists => {}
                // File based locking isn't going to work for some reason.
                _ => return None,
            },
        }

        // Check whether it's okay to bust the lock.
        let metadata = match fs::metadata(path) {
            Ok(metadata) => metadata,
            Err(io_error) => match io_error.kind() {
                // Other holder of the lock finished. Retry.
                io::ErrorKind::NotFound => continue,
                _ => return None,
            },
        };

        let Ok(modified) = metadata.modified() else {
            return None;
        };

        if is_stale(modified) {
            take_over(path);
            continue;
        }

        // Try again shortly.
        thread::sleep(HEARTBEAT);
    }
}

fn is_stale(modified: SystemTime) -> bool {
    let now = SystemTime::now();
    let considered_stale = now - STALE_AFTER;
    let considered_future = now + STALE_AFTER;
    modified < considered_stale || considered_future < modified
}

// Remove an abandoned lock. Only one test at a time may do this, and it checks
// again under that claim that the lock is still abandoned, so two tests can't
// both take over and the lock of a test that just refreshed it is left alone.
fn take_over(path: &Path) {
    let claim = path.with_extension("takeover");
    match OpenOptions::new().write(true).create_new(true).open(&claim) {
        Ok(_) => {}
        Err(io_error) => {
            if io_error.kind() == io::ErrorKind::AlreadyExists {
                // Another test is taking over. Clear its claim if it died.
                let claim_is_stale = fs::metadata(&claim)
                    .and_then(|metadata| metadata.modified())
                    .map(is_stale)
                    .unwrap_or(true);
                if claim_is_stale {
                    let _ = fs::remove_file(&claim);
                }
            }
            return;
        }
    }

    let still_stale = fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .map(is_stale)
        .unwrap_or(true);
    if still_stale {
        let _ = fs::remove_file(path);
    }

    let _ = fs::remove_file(&claim);
}

// Bump mtime periodically while test directory is in use.
fn heartbeat(lockfile: File, done: Arc<AtomicBool>) {
    loop {
        thread::sleep(HEARTBEAT);
        if done.load(Ordering::Acquire) || lockfile.set_modified(SystemTime::now()).is_err() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("trybuild-flock-{}-{name}", process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn dropping_old_holder_keeps_new_lock() {
        let dir = scratch("drop");
        let path = dir.join(".lock");

        let lock = FileLock::acquire(&path).unwrap();
        // Another test took the lock over while we were running.
        fs::write(&path, "taken-over").unwrap();

        drop(lock);

        assert!(
            path.exists(),
            "old holder deleted the new holder's lock file",
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn concurrent_takeover_of_stale_lock_has_one_holder() {
        for round in 0..3 {
            let dir = scratch(&format!("takeover-{round}"));
            let path = dir.join(".lock");

            fs::write(&path, "abandoned").unwrap();
            let stale = OpenOptions::new().write(true).open(&path).unwrap();
            stale
                .set_modified(SystemTime::now() - 2 * STALE_AFTER)
                .unwrap();
            drop(stale);

            let threads = 3;
            let barrier = Arc::new(Barrier::new(threads));
            let holders = Arc::new(AtomicU64::new(0));
            let max = Arc::new(AtomicU64::new(0));
            let mut handles = Vec::new();
            for _ in 0..threads {
                let path = path.clone();
                let barrier = Arc::clone(&barrier);
                let holders = Arc::clone(&holders);
                let max = Arc::clone(&max);
                handles.push(thread::spawn(move || {
                    barrier.wait();
                    let lock = FileLock::acquire(&path).unwrap();
                    let now = holders.fetch_add(1, Ordering::SeqCst) + 1;
                    max.fetch_max(now, Ordering::SeqCst);
                    thread::sleep(Duration::from_millis(50));
                    holders.fetch_sub(1, Ordering::SeqCst);
                    drop(lock);
                }));
            }
            for handle in handles {
                handle.join().unwrap();
            }

            assert_eq!(
                max.load(Ordering::SeqCst),
                1,
                "round {round}: more than one test held the lock",
            );
            let _ = fs::remove_dir_all(dir);
        }
    }
}
