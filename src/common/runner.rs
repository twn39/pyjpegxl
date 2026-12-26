use jpegxl_rs::parallel::ParallelRunner;
use jpegxl_sys::threads::parallel_runner::JxlParallelRunner;
use jpegxl_sys::threads::resizable_parallel_runner::{
    JxlResizableParallelRunner, JxlResizableParallelRunnerCreate,
    JxlResizableParallelRunnerDestroy, JxlResizableParallelRunnerSetThreads,
    JxlResizableParallelRunnerSuggestThreads,
};
use jpegxl_sys::threads::thread_parallel_runner::JxlThreadParallelRunnerDefaultNumWorkerThreads;
use pyo3::prelude::*;
use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

static GLOBAL_NUM_THREADS: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_JXL_CALLS: AtomicUsize = AtomicUsize::new(0);

pub struct ActiveCallGuard;

impl ActiveCallGuard {
    pub fn enter() -> Self {
        ACTIVE_JXL_CALLS.fetch_add(1, Ordering::Relaxed);
        Self
    }
}

impl Drop for ActiveCallGuard {
    fn drop(&mut self) {
        ACTIVE_JXL_CALLS.fetch_sub(1, Ordering::Relaxed);
    }
}

thread_local! {
    static TLS_LOCAL_THREADS: Cell<Option<usize>> = const { Cell::new(None) };
    static TLS_RUNNER: RefCell<Option<Arc<SharedCRunner>>> = const { RefCell::new(None) };
}

#[pyfunction]
pub fn set_num_threads(n: usize) {
    GLOBAL_NUM_THREADS.store(n, Ordering::SeqCst);
}

#[pyfunction]
pub fn get_num_threads() -> usize {
    GLOBAL_NUM_THREADS.load(Ordering::SeqCst)
}

#[pyfunction]
pub fn _set_local_num_threads(n: Option<usize>) -> Option<usize> {
    TLS_LOCAL_THREADS.with(|cell| cell.replace(n))
}

fn configured_threads() -> usize {
    TLS_LOCAL_THREADS
        .with(|cell| cell.get())
        .unwrap_or_else(|| GLOBAL_NUM_THREADS.load(Ordering::Relaxed))
}

pub struct SharedCRunner {
    ptr: *mut c_void,
    last_threads: AtomicUsize,
}

unsafe impl Send for SharedCRunner {}
unsafe impl Sync for SharedCRunner {}

impl Drop for SharedCRunner {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                JxlResizableParallelRunnerDestroy(self.ptr);
            }
        }
    }
}

impl SharedCRunner {
    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn runner_fn(&self) -> JxlParallelRunner {
        JxlResizableParallelRunner
    }

    fn set_threads(&self, num_threads: usize) {
        let target = num_threads.max(1);
        if self.last_threads.load(Ordering::Relaxed) != target {
            unsafe {
                JxlResizableParallelRunnerSetThreads(self.ptr, target);
            }
            self.last_threads.store(target, Ordering::Relaxed);
        }
    }

    pub fn configure_for_image(&self, width: u32, height: u32) {
        let cfg = configured_threads();
        let target = if cfg == 0 {
            let suggested = unsafe {
                JxlResizableParallelRunnerSuggestThreads(width as u64, height as u64) as usize
            };
            let total_cores = unsafe { JxlThreadParallelRunnerDefaultNumWorkerThreads() }.max(1);
            let active = ACTIVE_JXL_CALLS.load(Ordering::Relaxed).max(1);
            let fair_share = (total_cores / active).max(1);
            suggested.min(fair_share).max(1)
        } else {
            cfg
        };
        self.set_threads(target);
    }

    pub fn configure_default(&self) {
        let cfg = configured_threads();
        let target = if cfg == 0 {
            let suggested = unsafe { JxlThreadParallelRunnerDefaultNumWorkerThreads() };
            let active = ACTIVE_JXL_CALLS.load(Ordering::Relaxed).max(1);
            (suggested / active).max(1)
        } else {
            cfg
        };
        self.set_threads(target);
    }
}

unsafe impl ParallelRunner for SharedCRunner {
    fn runner(&self) -> JxlParallelRunner {
        JxlResizableParallelRunner
    }

    fn as_opaque_ptr(&self) -> *mut c_void {
        self.ptr
    }
}

pub fn get_shared_c_runner() -> Option<Arc<SharedCRunner>> {
    if configured_threads() == 1 {
        return None;
    }

    TLS_RUNNER.with(|cell| {
        let mut borrow = cell.borrow_mut();
        if let Some(ref runner) = *borrow {
            return Some(runner.clone());
        }

        let ptr = unsafe { JxlResizableParallelRunnerCreate(ptr::null()) };
        if ptr.is_null() {
            return None;
        }

        let shared = Arc::new(SharedCRunner {
            ptr,
            last_threads: AtomicUsize::new(1),
        });
        *borrow = Some(shared.clone());
        Some(shared)
    })
}
