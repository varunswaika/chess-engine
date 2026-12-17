//! Allocation hints for the large history and transposition tables.
//!
//! On Linux, transparent huge pages cover big tables with far fewer TLB
//! entries. The hint is only advisory; every other platform allocates the
//! same vector without it.

/// Allocates `len` copies of `value`, advising huge pages when the buffer is
/// large enough to benefit.
/// Allocates `len` values produced by `make`, advising huge pages when the
/// buffer is large enough to benefit.
pub(crate) fn large_vec_with<T>(len: usize, mut make: impl FnMut() -> T) -> Vec<T> {
    #[cfg(target_os = "linux")]
    {
        let bytes = len.saturating_mul(std::mem::size_of::<T>());
        if bytes >= 2 * 1024 * 1024 {
            let mut vector: Vec<T> = Vec::with_capacity(len);
            advise_huge_pages(vector.as_mut_ptr().cast::<u8>(), bytes);
            vector.resize_with(len, &mut make);
            return vector;
        }
    }
    (0..len).map(|_| make()).collect()
}

pub(crate) fn large_vec<T: Clone>(len: usize, value: T) -> Vec<T> {
    #[cfg(target_os = "linux")]
    {
        let bytes = len.saturating_mul(std::mem::size_of::<T>());
        if bytes >= 2 * 1024 * 1024 {
            let mut vector: Vec<T> = Vec::with_capacity(len);
            advise_huge_pages(vector.as_mut_ptr().cast::<u8>(), bytes);
            vector.resize(len, value);
            return vector;
        }
    }
    vec![value; len]
}

#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
fn advise_huge_pages(ptr: *mut u8, len: usize) {
    use std::ffi::c_void;
    extern "C" {
        fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    }
    const MADV_HUGEPAGE: i32 = 14;
    // SAFETY: `madvise` is called on wholly contained pages of the freshly
    // allocated buffer and only sets a memory hint; failures are ignored.
    unsafe {
        let start = (ptr as usize).wrapping_add(0xFFF) & !0xFFF;
        let end = (ptr as usize).wrapping_add(len) & !0xFFF;
        if end > start {
            let _ = madvise(start as *mut c_void, end - start, MADV_HUGEPAGE);
        }
    }
}
