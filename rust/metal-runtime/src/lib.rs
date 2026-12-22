//! Typed shared storage and ownership-based Metal submissions.
//! The caller is responsible for matching arbitrary MSL to its launch.
use metal_runtime_sys as sys;
use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll, Waker},
};

type WakeSlot = Mutex<Option<Waker>>;
unsafe extern "C" fn completed(_: sys::MRStatus, context: *mut std::ffi::c_void) {
    // Successful submission transfers exactly one Arc to this callback.
    let slot = unsafe { Arc::<WakeSlot>::from_raw(context.cast()) };
    let waker = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(w) = waker {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| w.wake()));
    }
}
use std::{
    ffi::{CStr, CString, c_char},
    marker::PhantomData,
    ptr::null_mut,
    slice,
};

#[derive(Debug)]
pub struct Error(pub String);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
type Result<T> = std::result::Result<T, Error>;

fn check(call: impl FnOnce(*mut *mut c_char) -> sys::MRStatus) -> Result<()> {
    let mut msg = null_mut();
    let code = call(&mut msg);
    if code == sys::MR_OK {
        return Ok(());
    }
    if msg.is_null() {
        return Err(Error(format!("Metal status {code}")));
    }
    // The C runtime transfers ownership of this NUL-terminated error.
    unsafe {
        let text = CStr::from_ptr(msg).to_string_lossy().into_owned();
        sys::mr_free_error_message(msg);
        Err(Error(text))
    }
}

/// # Safety
/// Types must have no padding, alignment at most 8, and accept every bit pattern.
pub unsafe trait Element: Unpin + Copy + 'static {}
unsafe impl Element for f32 {}
unsafe impl Element for i32 {}
unsafe impl Element for u32 {}
unsafe impl Element for u8 {}

pub struct Buffer<T: Element> {
    raw: *mut sys::MRBuffer,
    len: usize,
    marker: PhantomData<T>,
}
impl<T: Element> Buffer<T> {
    pub fn from_slice(values: &[T]) -> Result<Self> {
        let mut raw = null_mut();
        check(|err| unsafe { sys::mr_buffer_alloc(size_of_val(values), &mut raw, err) })?;
        let buf = Self {
            raw,
            len: values.len(),
            marker: PhantomData,
        };
        // Initialize storage before constructing any Rust references to it.
        unsafe {
            std::ptr::copy_nonoverlapping(values.as_ptr(), buf.data(), buf.len);
        }
        Ok(buf)
    }
    fn data(&self) -> *mut T {
        unsafe { sys::mr_buffer_contents(self.raw).cast() }
    }
    pub fn as_slice(&self) -> &[T] {
        unsafe { slice::from_raw_parts(self.data(), self.len) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { slice::from_raw_parts_mut(self.data(), self.len) }
    }
}
impl<T: Element> Drop for Buffer<T> {
    fn drop(&mut self) {
        unsafe { sys::mr_release_buffer(self.raw) }
    }
}

pub struct Kernel(*mut sys::MRPipeline);
impl Kernel {
    pub fn compile(source: &str, entry: &str) -> Result<Self> {
        let name = CString::new(entry).map_err(|_| Error("entry contains NUL".into()))?;
        let mut library = null_mut();
        let mut pipeline = null_mut();
        check(|err| unsafe {
            sys::mr_compile_library(
                source.as_ptr().cast(),
                source.len(),
                sys::MR_MATH_MODE_SAFE,
                &mut library,
                err,
            )
        })?;
        let result = check(|err| unsafe {
            sys::mr_get_pipeline(library, name.as_ptr(), &mut pipeline, err)
        });
        unsafe { sys::mr_release_library(library) };
        result.map(|_| Self(pipeline))
    }
}
impl Drop for Kernel {
    fn drop(&mut self) {
        unsafe { sys::mr_release_pipeline(self.0) }
    }
}

/// Owns the buffers so no host slice can alias pending GPU writes.
pub struct Batch<T: Element> {
    raw: *mut sys::MRBatch,
    buffers: Vec<Buffer<T>>,
}
impl<T: Element> Batch<T> {
    pub fn new(buffers: Vec<Buffer<T>>) -> Result<Self> {
        let mut raw = null_mut();
        check(|err| unsafe { sys::mr_batch_create(&mut raw, err) })?;
        Ok(Self { raw, buffers })
    }
    /// Bind buffers in slot order and dispatch using the default group size.
    ///
    /// # Safety
    /// The kernel must match T and the selected buffers, access only in-bounds
    /// elements, avoid data races and be valid for the automatic group shape.
    pub unsafe fn launch(
        &mut self,
        kernel: &Kernel,
        grid: [usize; 3],
        slots: &[usize],
    ) -> Result<()> {
        let args = slots
            .iter()
            .map(|&i| {
                self.buffers
                    .get(i)
                    .map(|b| b.raw)
                    .ok_or_else(|| Error("unknown buffer slot".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let offsets = vec![0; args.len()];
        let desc = sys::MRLaunchDesc {
            pipeline: kernel.0,
            buffers: args.as_ptr(),
            buffer_offsets: offsets.as_ptr(),
            buffer_count: args.len(),
            grid_x: grid[0],
            grid_y: grid[1],
            grid_z: grid[2],
            ..Default::default()
        };
        check(|err| unsafe { sys::mr_batch_add(self.raw, &desc, err) })
    }
    pub fn submit(self) -> Result<Submission<T>> {
        let slot = Arc::new(WakeSlot::new(None));
        let ctx = Arc::into_raw(slot.clone());
        let registration = check(|err| unsafe {
            sys::mr_batch_on_complete(self.raw, Some(completed), ctx.cast_mut().cast(), err)
        });
        if let Err(e) =
            registration.and_then(|_| check(|err| unsafe { sys::mr_batch_commit(self.raw, err) }))
        {
            // This private batch has never been submitted on error.
            unsafe { drop(Arc::from_raw(ctx)) };
            return Err(e);
        }
        Ok(Submission(self, slot))
    }
}
impl<T: Element> Drop for Batch<T> {
    fn drop(&mut self) {
        unsafe { sys::mr_release_batch(self.raw) }
    }
}

pub struct Submission<T: Element>(Batch<T>, Arc<WakeSlot>);

impl<T: Element> Future for Submission<T> {
    type Output = Result<Vec<Buffer<T>>>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        // Install before checking status so a racing completion cannot be missed.
        let old = this
            .1
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replace(cx.waker().clone());
        drop(old);
        if this.done()? {
            this.1.lock().unwrap_or_else(|e| e.into_inner()).take();
            Poll::Ready(Ok(std::mem::take(&mut this.0.buffers)))
        } else {
            Poll::Pending
        }
    }
}
impl<T: Element> Submission<T> {
    pub fn done(&self) -> Result<bool> {
        let mut done = 0;
        check(|err| unsafe { sys::mr_batch_poll(self.0.raw, &mut done, err) })?;
        Ok(done != 0)
    }
    pub fn wait(mut self) -> Result<Vec<Buffer<T>>> {
        check(|err| unsafe { sys::mr_batch_wait(self.0.raw, err) })?;
        Ok(std::mem::take(&mut self.0.buffers))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replay() -> Result<()> {
        let kernel = Kernel::compile(
            "#include <metal_stdlib>\nkernel void add(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i]+=1; }",
            "add",
        )?;
        let buf = Buffer::from_slice(&[0.0f32; 128])?;
        let mut batch = Batch::new(vec![buf])?;
        for _ in 0..4 {
            // One thread per f32, one independent write per thread.
            unsafe {
                batch.launch(&kernel, [128, 1, 1], &[0])?;
            }
        }
        struct Notify(std::thread::Thread);
        impl std::task::Wake for Notify {
            fn wake(self: Arc<Self>) {
                self.0.unpark();
            }
        }
        let wake = Waker::from(Arc::new(Notify(std::thread::current())));
        let mut cx = Context::from_waker(&wake);
        let mut future = batch.submit()?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let buffers = loop {
            if let Poll::Ready(result) = Pin::new(&mut future).poll(&mut cx) {
                break result?;
            }
            assert!(std::time::Instant::now() < deadline);
            std::thread::park_timeout(std::time::Duration::from_secs(1));
        };
        assert_eq!(buffers[0].as_slice(), &[4.0; 128]);
        Ok(())
    }
}
