//! Cooperative cancellation token (`Send + Sync`, zero async runtime dependency) for
//! long-running directory scans, full-workspace verifications, and batch mutations.

use crate::error::EngineError;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Thread-safe cooperative cancellation token shared between protocol handlers and the
/// synchronous `Engine` core (`docs/spec/05` §1.2, error code `-32099 Cancelled`).
#[derive(Debug, Clone, Default)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl CancellationToken {
    /// Creates an active (non-cancelled) token.
    #[inline]
    pub fn new() -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Marks this token (and all clones) as cancelled.
    #[inline]
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Returns `true` if [`Self::cancel`] has been called.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Cooperative checkpoint: returns `Err(EngineError::Cancelled)` if cancelled.
    #[inline]
    pub fn check(&self) -> Result<(), EngineError> {
        if self.is_cancelled() {
            Err(EngineError::Cancelled)
        } else {
            Ok(())
        }
    }

    /// Returns a cloned handle to the underlying `AtomicBool` for lower-layer cooperative polling.
    #[inline]
    pub fn atomic_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancelled)
    }
}
