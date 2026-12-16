//! Memory that arrays share: aligned, counted, and never reachable outside its bounds.
//!
//! The bytes are only ever touched through raw pointers, never through references, so many
//! arrays may read and write the same storage without breaking Rust's rules on aliasing. As in
//! NumPy, writing the same bytes from two threads at once is the caller's mistake: every way to
//! write through a shared storage is `unsafe` and says so.

use std::alloc::{self, Layout};
use std::any::Any;
use std::fmt;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Alignment of the storage that numers allocates: a cache line, enough for every SIMD load.
pub const ALIGN: usize = 64;

/// A block of bytes that arrays point into.
pub struct Storage {
    ptr: NonNull<u8>,
    len: usize,
    owner: Owner,
    exports: AtomicUsize,
}

enum Owner {
    /// Allocated here with `Layout::from_size_align(len, ALIGN)`, unless `len` is 0.
    Own,
    /// Someone else's memory, kept alive by whatever is in the box: a NumPy array, a `Vec`.
    Foreign(#[allow(dead_code)] Box<dyn Any + Send + Sync>),
}

// SAFETY: the storage owns its bytes or keeps their owner alive, and `Owner::Foreign` is
// `Send + Sync`. Concurrent writes can only happen through `unsafe` APIs, whose callers promise
// there are none.
unsafe impl Send for Storage {}
unsafe impl Sync for Storage {}

impl Storage {
    /// `len` zero bytes. Freshly allocated pages cost nothing until they are touched.
    pub fn zeroed(len: usize) -> Self {
        let ptr = if len == 0 {
            // Nothing is ever read here, but views check the alignment of the address.
            NonNull::new(std::ptr::without_provenance_mut(ALIGN)).expect("not null")
        } else {
            let layout = Layout::from_size_align(len, ALIGN).expect("size fits isize");
            // SAFETY: the size is not 0.
            let ptr = unsafe { alloc::alloc_zeroed(layout) };
            NonNull::new(ptr).unwrap_or_else(|| alloc::handle_alloc_error(layout))
        };
        Storage {
            ptr,
            len,
            owner: Owner::Own,
            exports: AtomicUsize::new(0),
        }
    }

    /// The memory of `v`, without copying it.
    pub fn from_vec<T: Copy + Send + Sync + 'static>(mut v: Vec<T>) -> Self {
        let len = std::mem::size_of_val(v.as_slice());
        let ptr = NonNull::new(v.as_mut_ptr().cast::<u8>()).expect("a Vec is never null");
        Storage {
            ptr,
            len,
            owner: Owner::Foreign(Box::new(v)),
            exports: AtomicUsize::new(0),
        }
    }

    /// Someone else's `len` bytes at `ptr`, kept alive by `owner`.
    ///
    /// # Safety
    /// `ptr` must be valid for reads of `len` bytes (and for writes, if arrays on it are
    /// writeable) for as long as `owner` lives, and the bytes must be initialized.
    pub unsafe fn foreign(ptr: NonNull<u8>, len: usize, owner: Box<dyn Any + Send + Sync>) -> Self {
        Storage {
            ptr,
            len,
            owner: Owner::Foreign(owner),
            exports: AtomicUsize::new(0),
        }
    }

    /// The first byte.
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// How many exports (a buffer given to Python, a DLPack capsule) are alive.
    pub fn exports(&self) -> usize {
        self.exports.load(Ordering::Acquire)
    }

    /// Counts an export until the guard is dropped. While any is alive, the bytes must stay
    /// where they are.
    pub fn export(&self) -> Export<'_> {
        self.exports.fetch_add(1, Ordering::AcqRel);
        Export(self)
    }

    /// Counts an export with no guard, for exports that outlive any borrow (a Python buffer).
    /// Each call must be matched by one [`Storage::release`].
    pub fn retain_export(&self) {
        self.exports.fetch_add(1, Ordering::AcqRel);
    }

    /// Ends an export counted by [`Storage::retain_export`].
    pub fn release(&self) {
        let before = self.exports.fetch_sub(1, Ordering::AcqRel);
        assert!(before > 0, "released an export that was never counted");
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        if matches!(self.owner, Owner::Own) && self.len > 0 {
            let layout = Layout::from_size_align(self.len, ALIGN).expect("checked on allocation");
            // SAFETY: allocated in `zeroed` with this layout.
            unsafe { alloc::dealloc(self.ptr.as_ptr(), layout) };
        }
    }
}

impl fmt::Debug for Storage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let owner = match self.owner {
            Owner::Own => "own",
            Owner::Foreign(_) => "foreign",
        };
        write!(
            f,
            "Storage({} bytes, {owner}, {} exports)",
            self.len,
            self.exports()
        )
    }
}

/// An export of a [`Storage`], counted until dropped.
pub struct Export<'a>(&'a Storage);

impl Drop for Export<'_> {
    fn drop(&mut self) {
        self.0.release();
    }
}
