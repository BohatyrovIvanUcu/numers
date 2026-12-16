//! Threads for long loops. The results are those of one thread, to the bit.

use std::hint::black_box;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

/// The pool: `NUMERS_NUM_THREADS` threads, or one per logical processor. None for one thread, and
/// in a child process after `fork`, which has none of the threads of its parent.
fn pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<(rayon::ThreadPool, u32)>> = OnceLock::new();
    let (pool, pid) = POOL
        .get_or_init(|| {
            // Elsewhere the floating point errors of other threads could not be collected.
            if !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
                return None;
            }
            let n = match std::env::var("NUMERS_NUM_THREADS") {
                Ok(n) => n.trim().parse().ok()?,
                Err(_) => std::thread::available_parallelism().map_or(1, |n| n.get()),
            };
            if n < 2 {
                return None;
            }
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .thread_name(|i| format!("numers-{i}"))
                .build()
                .ok()?;
            Some((pool, std::process::id()))
        })
        .as_ref()?;
    (*pid == std::process::id()).then_some(pool)
}

/// The floating point errors this thread has raised, which it forgets: the low bits of MXCSR on
/// x86-64 and of FPSR on ARM, where the C library's `fetestexcept` finds them too.
#[inline]
fn take_errors() -> u32 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: only the sticky error bits of this thread's MXCSR change.
    unsafe {
        let mut csr = 0u32;
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut csr, options(nostack, preserves_flags));
        let clear = csr & !0x3f;
        std::arch::asm!("ldmxcsr [{}]", in(reg) &clear, options(nostack, preserves_flags));
        csr & 0x3f
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: only the sticky error bits of this thread's FPSR change.
    unsafe {
        let fpsr: u64;
        std::arch::asm!("mrs {}, fpsr", out(reg) fpsr, options(nostack, preserves_flags));
        std::arch::asm!("msr fpsr, {}", in(reg) fpsr & !0x9f, options(nostack, preserves_flags));
        (fpsr & 0x9f) as u32
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    0
}

/// Raises errors that [`take_errors`] gave, in this thread.
#[inline]
fn raise(errors: u32) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: only sets sticky error bits.
    unsafe {
        let mut csr = 0u32;
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut csr, options(nostack, preserves_flags));
        let set = csr | errors;
        std::arch::asm!("ldmxcsr [{}]", in(reg) &set, options(nostack, preserves_flags));
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: only sets sticky error bits.
    unsafe {
        let fpsr: u64;
        std::arch::asm!("mrs {}, fpsr", out(reg) fpsr, options(nostack, preserves_flags));
        let set = fpsr | errors as u64;
        std::arch::asm!("msr fpsr, {}", in(reg) set, options(nostack, preserves_flags));
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = errors;
}

/// Lets a value cross threads that the compiler cannot see are safe to cross.
pub(crate) struct Shared<T>(pub(crate) T);
// SAFETY: see the callers.
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}
impl<T> Shared<T> {
    // A method, so that closures take the whole `Shared` and not its field.
    fn get(&self) -> &T {
        &self.0
    }
    pub(crate) fn into_inner(self) -> T {
        self.0
    }
}

/// Calls `run(from, to)` for pieces of `0..n` that cover it, of at least `grain` each, on
/// several threads when there is more than one piece. Errors they raise are raised here.
///
/// # Safety
/// `run` may be called from several threads at once, for different pieces.
pub(crate) unsafe fn pieces(n: usize, grain: usize, run: impl Fn(usize, usize)) {
    let pool = match pool() {
        Some(pool) if n >= 2 * grain => pool,
        _ => return run(0, n),
    };
    let count = (n / grain).min(pool.current_num_threads());
    let mine = take_errors();
    let errors = AtomicU32::new(0);
    let run = Shared(&run);
    pool.scope(|s| {
        for i in 0..count {
            let (run, errors) = (&run, &errors);
            s.spawn(move |_| {
                take_errors();
                (run.get())(n * i / count, n * (i + 1) / count);
                errors.fetch_or(take_errors(), Ordering::Relaxed);
            });
        }
    });
    raise(mine | errors.into_inner());
}

/// `(a(), b())`, on two threads if there are. Errors they raise are raised here.
///
/// # Safety
/// `a` and `b` may run on other threads than this one, at the same time.
pub(crate) unsafe fn join<A, B>(a: impl FnOnce() -> A, b: impl FnOnce() -> B) -> (A, B) {
    let Some(pool) = pool() else {
        return (a(), b());
    };
    let mine = take_errors();
    let (a, b) = (Shared(a), Shared(b));
    let (a, b) = pool.install(move || {
        rayon::join(
            move || {
                take_errors();
                let r = black_box(a.into_inner()());
                Shared((r, take_errors()))
            },
            move || {
                take_errors();
                let r = black_box(b.into_inner()());
                Shared((r, take_errors()))
            },
        )
    });
    let ((a, ea), (b, eb)) = (a.into_inner(), b.into_inner());
    raise(mine | ea | eb);
    (a, b)
}

/// Multiplications in a matrix product from which threads pay off: 1024 x 1024 x 1024. Below,
/// waking every thread of the pool (see `faer`) can cost a time slice of the system's scheduler
/// on a busy machine, more than the work saves, the more so with NumPy's BLAS threads beside.
// ponytail: the broadcast in `faer` sets this floor; collect the errors without it to go lower.
pub(crate) const GEMM_THREADS: usize = 1 << 30;

/// `f()` on the pool, with faer's parallelism set to it, or on one thread where there is none
/// or the work is too small to share. Errors raised on any thread of the pool meanwhile are
/// raised here.
///
/// # Safety
/// `f` runs on another thread.
pub(crate) unsafe fn faer<R>(threads: bool, f: impl FnOnce() -> R) -> R {
    let Some(pool) = pool().filter(|_| threads) else {
        // Not faer's own default: that would start rayon's global pool.
        faer::set_global_parallelism(faer::Par::Seq);
        return f();
    };
    if pool.current_thread_index().is_some() {
        return f(); // inside an outer call, which collects the errors
    }
    faer::set_global_parallelism(faer::Par::rayon(pool.current_num_threads()));
    let mine = take_errors();
    let f = Shared(f);
    let r = pool.install(move || {
        take_errors();
        let r = black_box(f.into_inner()());
        Shared((r, take_errors()))
    });
    let others = pool
        .broadcast(|_| take_errors())
        .into_iter()
        .fold(0, |a, b| a | b);
    let (r, errors) = r.into_inner();
    raise(mine | errors | others);
    r
}

#[cfg(test)]
mod tests {
    /// Errors raised on other threads reach this one; the work is all done.
    #[test]
    fn errors_come_back() {
        let n = 1 << 20;
        let out: Vec<_> = (0..n)
            .map(|_| std::sync::atomic::AtomicU32::new(0))
            .collect();
        super::take_errors();
        // SAFETY: atomics.
        unsafe {
            super::pieces(n, 1000, |from, to| {
                for x in &out[from..to] {
                    x.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                if to == n {
                    std::hint::black_box(std::hint::black_box(1e308f64) * 10.0); // overflow
                }
            })
        };
        assert!(
            out.iter()
                .all(|x| x.load(std::sync::atomic::Ordering::Relaxed) == 1)
        );
        let errors = super::take_errors();
        #[cfg(target_arch = "x86_64")]
        assert_eq!(errors & 0x08, 0x08);
        #[cfg(target_arch = "aarch64")]
        assert_eq!(errors & 0x04, 0x04);
        let _ = errors;
        let (a, b) = unsafe { super::join(|| std::hint::black_box(0.0f64) / 0.0, || 2) };
        assert!(a.is_nan() && b == 2);
        assert_ne!(super::take_errors() & 1, 0); // invalid
    }
}
