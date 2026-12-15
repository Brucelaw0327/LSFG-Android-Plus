#![allow(static_mut_refs)]
//! Rust port of LSFG-Android-Application/app/src/main/cpp/crash_reporter.cpp.
//!
//! Native ring logger, optional on-disk log mirror, and crash signal handler.
//! The C++ bridge keeps the variadic ring_logf and forwards formatted strings
//! to lsfg_ring_log().

use std::ffi::{c_char, c_int, c_void, CStr};
use std::io::Write;
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::Mutex;

const MAX_FRAMES: i32 = 64;
const LOG_RING_BYTES: usize = 128 * 1024;

const ANDROID_LOG_ERROR: c_int = 6;
const ANDROID_LOG_WARN: c_int = 5;
const ANDROID_LOG_INFO: c_int = 4;

static mut RING_BUF: [u8; LOG_RING_BYTES] = [0u8; LOG_RING_BYTES];
static RING_HEAD: AtomicUsize = AtomicUsize::new(0);
static RING_WRAPPED: AtomicBool = AtomicBool::new(false);
static RING_FD: AtomicI32 = AtomicI32::new(-1);
static RING_MUTEX: Mutex<()> = Mutex::new(());
static INITIALIZED: AtomicBool = AtomicBool::new(false);
static mut CRASH_PATH: [u8; 512] = [0u8; 512];
static mut PREV_PTR: *mut libc::sigaction = std::ptr::null_mut();
static mut ALT_BUF: [u8; 64 * 1024] = [0u8; 64 * 1024];

const SIGNALS: [c_int; 6] = [
    libc::SIGSEGV,
    libc::SIGABRT,
    libc::SIGBUS,
    libc::SIGFPE,
    libc::SIGILL,
    libc::SIGTRAP,
];

#[cfg(target_os = "android")]
extern "C" {
    fn __android_log_write(prio: c_int, tag: *const c_char, text: *const c_char) -> c_int;
    fn __system_property_get(name: *const c_char, value: *mut c_char) -> c_int;
}

#[cfg(not(target_os = "android"))]
unsafe fn __android_log_write(_prio: c_int, _tag: *const c_char, _text: *const c_char) -> c_int {
    0
}

#[cfg(not(target_os = "android"))]
unsafe fn __system_property_get(_name: *const c_char, _value: *mut c_char) -> c_int {
    0
}

extern "C" {
    fn dladdr(addr: *const c_void, info: *mut DlInfo) -> c_int;
    fn _Unwind_Backtrace(trace: extern "C" fn(*mut c_void, *mut c_void) -> c_int, arg: *mut c_void) -> c_int;
    fn _Unwind_GetIP(ctx: *mut c_void) -> usize;
}

#[repr(C)]
struct DlInfo {
    dli_fname: *const c_char,
    dli_fbase: *mut c_void,
    dli_sname: *const c_char,
    dli_saddr: *mut c_void,
}

struct UnwindCtx {
    fd: c_int,
    count: i32,
}

unsafe fn sig_write(fd: c_int, data: &[u8]) {
    if fd < 0 || data.is_empty() {
        return;
    }
    let mut done = 0usize;
    while done < data.len() {
        let r = libc::write(
            fd,
            data.as_ptr().add(done) as *const c_void,
            data.len() - done,
        );
        if r <= 0 {
            if r == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            break;
        }
        done += r as usize;
    }
}

unsafe fn sig_write_hex(fd: c_int, mut v: usize) {
    let digits = b"0123456789abcdef";
    let full = 2 * std::mem::size_of::<usize>();
    let mut out = [0u8; 2 + 2 * 8 + 1]; // enough for 64-bit pointers
    out[0] = b'0';
    out[1] = b'x';
    for i in (0..full).rev() {
        out[2 + i] = digits[v & 0xF];
        v >>= 4;
    }
    sig_write(fd, &out[..2 + full]);
}

unsafe fn sig_write_dec(fd: c_int, v: i64) {
    if v == 0 {
        sig_write(fd, b"0");
        return;
    }
    let mut out = [0u8; 32];
    let mut i = out.len();
    let neg = v < 0;
    let mut uv: u128 = if neg {
        v.unsigned_abs() as u128
    } else {
        v as u128
    };
    while uv > 0 && i > 0 {
        i -= 1;
        out[i] = b'0' + (uv % 10) as u8;
        uv /= 10;
    }
    if neg && i > 0 {
        i -= 1;
        out[i] = b'-';
    }
    sig_write(fd, &out[i..]);
}

fn signo_name(sig: c_int) -> &'static [u8] {
    match sig {
        libc::SIGSEGV => b"SIGSEGV",
        libc::SIGABRT => b"SIGABRT",
        libc::SIGBUS => b"SIGBUS",
        libc::SIGFPE => b"SIGFPE",
        libc::SIGILL => b"SIGILL",
        libc::SIGTRAP => b"SIGTRAP",
        _ => b"signal",
    }
}

unsafe fn dump_ring_locked(fd: c_int) {
    let wrapped = RING_WRAPPED.load(Ordering::Acquire);
    let head = RING_HEAD.load(Ordering::Acquire);
    let buf = &RING_BUF[..];
    if !wrapped {
        if head > 0 {
            sig_write(fd, &buf[..head]);
        }
        return;
    }
    if LOG_RING_BYTES > head {
        sig_write(fd, &buf[head..]);
    }
    if head > 0 {
        sig_write(fd, &buf[..head]);
    }
}

unsafe fn append_prop(fd: c_int, label: &[u8], key: *const c_char) {
    let mut buf = [0u8; 128];
    let _len = __system_property_get(key, buf.as_mut_ptr() as *mut c_char);
    sig_write(fd, label);
    let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    sig_write(fd, &buf[..len]);
    sig_write(fd, b"\n");
}

extern "C" fn unwind_cb(ctx: *mut c_void, arg: *mut c_void) -> c_int {
    unsafe {
        let uc = &mut *(arg as *mut UnwindCtx);
        if uc.count >= MAX_FRAMES {
            return 5; // _URC_END_OF_STACK
        }
        let pc = _Unwind_GetIP(ctx);
        if pc == 0 {
            return 5;
        }
        sig_write(uc.fd, b"  #");
        sig_write_dec(uc.fd, uc.count as i64);
        sig_write(uc.fd, b" pc ");
        sig_write_hex(uc.fd, pc);

        let mut info: DlInfo = std::mem::zeroed();
        if dladdr(pc as *const c_void, &mut info) != 0 && !info.dli_fname.is_null() {
            sig_write(uc.fd, b"  ");
            let fname = CStr::from_ptr(info.dli_fname).to_bytes();
            sig_write(uc.fd, fname);
            let base = info.dli_fbase as usize;
            if base != 0 && pc >= base {
                sig_write(uc.fd, b"+");
                sig_write_hex(uc.fd, pc - base);
            }
            if !info.dli_sname.is_null() {
                sig_write(uc.fd, b" ");
                let sname = CStr::from_ptr(info.dli_sname).to_bytes();
                sig_write(uc.fd, sname);
            }
        }
        sig_write(uc.fd, b"\n");
        uc.count += 1;
        0 // _URC_NO_REASON
    }
}

extern "C" fn signal_handler(sig: c_int, info: *mut libc::siginfo_t, _ucontext: *mut c_void) {
    unsafe {
        let crash_ptr = std::ptr::addr_of!(CRASH_PATH) as *const c_char;
        let mut fd = -1;
        if CRASH_PATH[0] != 0 {
            fd = libc::open(
                crash_ptr,
                libc::O_WRONLY | libc::O_CREAT | libc::O_TRUNC,
                0o644,
            );
        }
        if fd < 0 {
            if !PREV_PTR.is_null() {
                libc::sigaction(sig, PREV_PTR, std::ptr::null_mut());
            }
            libc::raise(sig);
            return;
        }

        sig_write(fd, b"=== LSFG native crash ===\n");
        sig_write(fd, b"signal: ");
        sig_write(fd, signo_name(sig));
        sig_write(fd, b" (");
        sig_write_dec(fd, sig as i64);
        sig_write(fd, b")\n");
        if !info.is_null() {
            let info_ref = &*info;
            sig_write(fd, b"si_code: ");
            sig_write_dec(fd, info_ref.si_code as i64);
            sig_write(fd, b"\nfault_addr: ");
            sig_write_hex(fd, info_ref.si_addr() as usize);
            sig_write(fd, b"\n");
        }
        sig_write(fd, b"pid: ");
        sig_write_dec(fd, libc::getpid() as i64);
        sig_write(fd, b" tid: ");
        sig_write_dec(fd, gettid() as i64);
        sig_write(fd, b"\n");

        append_prop(fd, b"device: ", c"ro.product.model".as_ptr());
        append_prop(fd, b"manufacturer: ", c"ro.product.manufacturer".as_ptr());
        append_prop(fd, b"android: ", c"ro.build.version.release".as_ptr());
        append_prop(fd, b"sdk: ", c"ro.build.version.sdk".as_ptr());
        append_prop(fd, b"soc: ", c"ro.soc.model".as_ptr());

        sig_write(fd, b"\n--- native backtrace ---\n");
        let mut uc = UnwindCtx { fd, count: 0 };
        _Unwind_Backtrace(unwind_cb, &mut uc as *mut _ as *mut c_void);
        if uc.count == 0 {
            sig_write(fd, b"  (empty - unwind unavailable)\n");
        }

        sig_write(fd, b"\n--- recent native log ---\n");
        dump_ring_locked(fd);
        sig_write(fd, b"=== end ===\n");

        libc::fsync(fd);
        libc::close(fd);

        if !PREV_PTR.is_null() {
            let prev_ptr = PREV_PTR;
            for (i, &s) in SIGNALS.iter().enumerate() {
                if s == sig {
                    libc::sigaction(sig, prev_ptr.add(i), std::ptr::null_mut());
                    break;
                }
            }
        }
        libc::raise(sig);
    }
}

unsafe fn install_handlers() {
    let mut alt_stack: libc::stack_t = std::mem::zeroed();
    alt_stack.ss_sp = ALT_BUF.as_mut_ptr() as *mut c_void;
    alt_stack.ss_size = ALT_BUF.len();
    alt_stack.ss_flags = 0;
    libc::sigaltstack(&alt_stack, std::ptr::null_mut());

    let prev_arr: [libc::sigaction; 6] = std::array::from_fn(|_| std::mem::zeroed());
    PREV_PTR = Box::into_raw(Box::new(prev_arr)) as *mut libc::sigaction;

    let mut sa: libc::sigaction = std::mem::zeroed();
    sa.sa_sigaction = signal_handler as *const () as usize;
    sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
    libc::sigemptyset(&mut sa.sa_mask);
    let prev = PREV_PTR;
    for (i, &sig) in SIGNALS.iter().enumerate() {
        libc::sigaction(sig, &sa, prev.add(i));
    }
}

#[cfg(target_os = "android")]
unsafe fn gettid() -> c_int {
    extern "C" {
        fn gettid() -> c_int;
    }
    gettid()
}

#[cfg(not(target_os = "android"))]
unsafe fn gettid() -> c_int {
    libc::syscall(libc::SYS_gettid) as c_int
}

pub fn init_crash_reporter(crash_path: &str, log_path: &str) {
    if INITIALIZED
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }
    unsafe {
        let bytes = crash_path.as_bytes();
        if !bytes.is_empty() && bytes.len() < CRASH_PATH.len() {
            CRASH_PATH[..bytes.len()].copy_from_slice(bytes);
            CRASH_PATH[bytes.len()] = 0;
        }
    }
    if !log_path.is_empty() {
        // Trim the log if it exceeds 1 MB, keeping the most recent 512 KB.
        if let Ok(meta) = std::fs::metadata(log_path) {
            if meta.len() > 1024 * 1024 {
                let keep = 512 * 1024usize;
                if let Ok(data) = std::fs::read(log_path) {
                    let start = data.len().saturating_sub(keep);
                    use std::os::unix::fs::OpenOptionsExt;
                    if let Ok(mut f) = std::fs::OpenOptions::new()
                        .write(true)
                        .truncate(true)
                        .mode(0o644)
                        .open(log_path)
                    {
                        let _ = f.write_all(&data[start..]);
                    }
                }
            }
        }
        use std::os::unix::fs::OpenOptionsExt;
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .append(true)
            .mode(0o644)
            .open(log_path)
        {
            let _ = file.write_all(b"\n=== new session ===\n");
            let fd = file.as_raw_fd();
            RING_FD.store(fd, Ordering::SeqCst);
            std::mem::forget(file);
        }
    }
    unsafe { install_handlers() };
}

pub fn ring_log(tag: &str, level: c_int, msg: &str) {
    let tag_bytes = if tag.is_empty() { b"lsfg".as_slice() } else { tag.as_bytes() };
    let msg_bytes = msg.as_bytes();
    let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
    unsafe {
        libc::clock_gettime(libc::CLOCK_REALTIME, &mut ts);
    }
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe {
        libc::localtime_r(&ts.tv_sec, &mut tm);
    }
    let lvl = if level == ANDROID_LOG_ERROR {
        'E'
    } else if level == ANDROID_LOG_WARN {
        'W'
    } else if level == ANDROID_LOG_INFO {
        'I'
    } else {
        'D'
    };
    let tag_str = String::from_utf8_lossy(tag_bytes);
    let msg_str = String::from_utf8_lossy(msg_bytes);
    let line = format!(
        "{:02}:{:02}:{:02}.{:03} {}/{}: {}\n",
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec,
        ts.tv_nsec / 1_000_000,
        lvl,
        tag_str,
        msg_str
    );
    let mut bytes = line.into_bytes();
    if bytes.len() > 1023 {
        bytes.truncate(1023);
    }

    // Write to logcat first.
    let ctag = std::ffi::CString::new(tag_bytes).unwrap_or_else(|_| std::ffi::CString::new("lsfg").unwrap());
    let cmsg = std::ffi::CString::new(msg_bytes).unwrap_or_else(|_| std::ffi::CString::new("").unwrap());
    unsafe {
        __android_log_write(level, ctag.as_ptr(), cmsg.as_ptr());
    }

    let _guard = RING_MUTEX.lock().unwrap();
    let mut head = RING_HEAD.load(Ordering::Relaxed);
    unsafe {
        let buf = std::ptr::addr_of_mut!(RING_BUF) as *mut u8;
        for &b in &bytes {
            *buf.add(head) = b;
            head += 1;
            if head >= LOG_RING_BYTES {
                head = 0;
                RING_WRAPPED.store(true, Ordering::Release);
            }
        }
    }
    RING_HEAD.store(head, Ordering::Release);

    let fd = RING_FD.load(Ordering::Relaxed);
    if fd >= 0 {
        unsafe {
            sig_write(fd, &bytes);
        }
    }
}

// C ABI ----------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn lsfg_log_init_crash_reporter(
    crash_path: *const c_char,
    log_path: *const c_char,
) {
    let crash = if crash_path.is_null() {
        ""
    } else {
        CStr::from_ptr(crash_path).to_str().unwrap_or("")
    };
    let log = if log_path.is_null() {
        ""
    } else {
        CStr::from_ptr(log_path).to_str().unwrap_or("")
    };
    init_crash_reporter(crash, log);
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_ring_log(
    tag: *const c_char,
    level: c_int,
    msg: *const c_char,
) {
    let tag_s = if tag.is_null() {
        "lsfg".to_string()
    } else {
        CStr::from_ptr(tag).to_string_lossy().into_owned()
    };
    let msg_s = if msg.is_null() {
        String::new()
    } else {
        CStr::from_ptr(msg).to_string_lossy().into_owned()
    };
    ring_log(&tag_s, level, &msg_s);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_log_writes_file_and_ring() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let log_path = std::env::temp_dir().join(format!("lsfg_log_test_{}_{}.log", std::process::id(), nanos));
        let log_s = log_path.to_str().unwrap().to_string();
        init_crash_reporter("", &log_s);
        ring_log("TAG", ANDROID_LOG_INFO, "hello world");
        let content = std::fs::read_to_string(&log_path).unwrap();
        assert!(content.contains("=== new session ==="));
        assert!(content.contains("I/TAG: hello world"));
        let _ = std::fs::remove_file(&log_path);
    }
}