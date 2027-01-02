//! Reusable scratch buffer for zero-allocation `*_into` image processing operators.

use crate::error::{Result, RustCvError};

/// Reusable scratch buffer for zero-allocation `*_into` image processing operators.
///
/// Operators that require temporary workspace (e.g., separable convolution intermediate rows
/// or temporary plane buffers) borrow `&mut ScratchBuf` so steady-state frame loops perform
/// zero heap allocations after warmup.
#[derive(Debug, Default, Clone)]
pub struct ScratchBuf {
    buf: Vec<u8>,
}

impl ScratchBuf {
    /// Create an empty scratch buffer with zero initial capacity.
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Create a scratch buffer pre-allocated with at least `bytes` bytes of capacity.
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            buf: Vec::with_capacity(bytes),
        }
    }

    /// Fallibly ensure at least `len` bytes exist and return a mutable slice of length `len`.
    ///
    /// Does not reallocate once `capacity() >= len`. The contents of the returned slice are
    /// **unspecified** (may contain stale bytes from previous uses); callers that require
    /// zero-initialized workspace must use [`Self::try_as_zeroed_slice`].
    ///
    /// # Errors
    ///
    /// Returns [`RustCvError::MemoryLimitExceeded`] if `len` exceeds `isize::MAX` or the
    /// backing allocation fails.
    pub fn try_as_mut_slice(&mut self, len: usize) -> Result<&mut [u8]> {
        if len > isize::MAX as usize {
            return Err(RustCvError::MemoryLimitExceeded(format!(
                "scratch buffer size {} exceeds address space limit",
                len
            )));
        }
        if len > self.buf.capacity() {
            let additional = len - self.buf.len();
            self.buf.try_reserve_exact(additional).map_err(|_| {
                RustCvError::MemoryLimitExceeded(format!(
                    "failed to allocate {} bytes for ScratchBuf",
                    len
                ))
            })?;
        }
        if self.buf.len() < len {
            self.buf.resize(len, 0);
        }
        Ok(&mut self.buf[..len])
    }

    /// Fallibly ensure at least `len` bytes exist, zero them, and return a mutable slice.
    ///
    /// # Errors
    ///
    /// Returns [`RustCvError::MemoryLimitExceeded`] if allocation fails.
    pub fn try_as_zeroed_slice(&mut self, len: usize) -> Result<&mut [u8]> {
        let slice = self.try_as_mut_slice(len)?;
        slice.fill(0);
        Ok(slice)
    }

    /// Ensure at least `len` bytes exist and return a mutable slice of length `len`.
    ///
    /// Does not reallocate once `capacity() >= len`. The contents of the returned slice are
    /// **unspecified** (may contain stale bytes from prior uses); use [`Self::as_zeroed_slice`]
    /// if zeroed memory is required, or [`Self::try_as_mut_slice`] for fallible OOM handling.
    pub fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        if self.buf.len() < len {
            self.buf.resize(len, 0);
        }
        &mut self.buf[..len]
    }

    /// Ensure at least `len` bytes exist, zero them, and return a mutable slice of length `len`.
    pub fn as_zeroed_slice(&mut self, len: usize) -> &mut [u8] {
        let slice = self.as_mut_slice(len);
        slice.fill(0);
        slice
    }

    /// Return the current allocated capacity in bytes.
    pub fn capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// Clear logical length to zero while preserving allocated capacity for reuse.
    pub fn clear(&mut self) {
        self.buf.clear();
    }
}
