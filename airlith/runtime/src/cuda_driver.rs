#![allow(non_snake_case, dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;
pub type CUdeviceptr = u64;

const CU_JIT_INFO_LOG_BUFFER: c_int = 3;
const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_int = 4;
const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;

const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;

type FnCuInit = unsafe extern "C" fn(c_uint) -> CUresult;
type FnCuDriverGetVersion = unsafe extern "C" fn(*mut c_int) -> CUresult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult;
type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult;
type FnCuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult;
type FnCuCtxCreateV2 = unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult;
type FnCuCtxSetCurrent = unsafe extern "C" fn(CUcontext) -> CUresult;
type FnCuMemAllocV2 = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult;
type FnCuMemFreeV2 = unsafe extern "C" fn(CUdeviceptr) -> CUresult;
type FnCuMemcpyHtoDV2 = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
type FnCuMemcpyDtoHV2 = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
type FnCuMemcpyHtoDAsyncV2 =
    unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult;
type FnCuMemcpyDtoHAsyncV2 =
    unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult;
type FnCuModuleLoadDataEx = unsafe extern "C" fn(
    *mut CUmodule,
    *const c_void,
    c_uint,
    *mut c_int,
    *mut *mut c_void,
) -> CUresult;
type FnCuModuleGetFunction =
    unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
type FnCuLaunchKernel = unsafe extern "C" fn(
    CUfunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CUstream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CUresult;
type FnCuCtxSynchronize = unsafe extern "C" fn() -> CUresult;
type FnCuStreamCreate = unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult;
type FnCuStreamSynchronize = unsafe extern "C" fn(CUstream) -> CUresult;
type FnCuStreamBeginCaptureV2 = unsafe extern "C" fn(CUstream, c_int) -> CUresult;
type FnCuStreamEndCapture = unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult;
type FnCuGraphInstantiateWithFlags =
    unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult;
type FnCuGraphLaunch = unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult;
type FnCuGraphDestroy = unsafe extern "C" fn(CUgraph) -> CUresult;
type FnCuGraphExecDestroy = unsafe extern "C" fn(CUgraphExec) -> CUresult;
type FnCuEventCreate = unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult;
type FnCuEventRecord = unsafe extern "C" fn(CUevent, CUstream) -> CUresult;
type FnCuEventSynchronize = unsafe extern "C" fn(CUevent) -> CUresult;
type FnCuEventElapsedTime = unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUresult;
type FnCuEventDestroyV2 = unsafe extern "C" fn(CUevent) -> CUresult;
type FnCuMemGetInfoV2 = unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult;
type FnCuModuleUnload = unsafe extern "C" fn(CUmodule) -> CUresult;
type FnCuStreamDestroyV2 = unsafe extern "C" fn(CUstream) -> CUresult;
type FnCuCtxDestroyV2 = unsafe extern "C" fn(CUcontext) -> CUresult;

pub struct DeviceInfo {
    pub name: String,
    pub driver_version: i32,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sm_count: i32,
}

pub struct CudaDriver {
    _lib: *mut c_void,
    pub ctx: CUcontext,
    pub stream: CUstream,
    pub info: DeviceInfo,
    cuCtxSetCurrent: FnCuCtxSetCurrent,
    cuMemAlloc: FnCuMemAllocV2,
    cuMemFree: FnCuMemFreeV2,
    cuMemcpyHtoD: FnCuMemcpyHtoDV2,
    cuMemcpyDtoH: FnCuMemcpyDtoHV2,
    cuMemcpyHtoDAsync: FnCuMemcpyHtoDAsyncV2,
    cuMemcpyDtoHAsync: FnCuMemcpyDtoHAsyncV2,
    cuModuleLoadDataEx: FnCuModuleLoadDataEx,
    cuModuleGetFunction: FnCuModuleGetFunction,
    cuLaunchKernel: FnCuLaunchKernel,
    cuCtxSynchronize: FnCuCtxSynchronize,
    cuStreamSynchronize: FnCuStreamSynchronize,
    cuStreamBeginCapture: Option<FnCuStreamBeginCaptureV2>,
    cuStreamEndCapture: Option<FnCuStreamEndCapture>,
    cuGraphInstantiateWithFlags: Option<FnCuGraphInstantiateWithFlags>,
    cuGraphLaunch: Option<FnCuGraphLaunch>,
    cuGraphDestroy: Option<FnCuGraphDestroy>,
    cuGraphExecDestroy: Option<FnCuGraphExecDestroy>,
    cuEventCreate: FnCuEventCreate,
    cuEventRecord: FnCuEventRecord,
    cuEventSynchronize: FnCuEventSynchronize,
    cuEventElapsedTime: FnCuEventElapsedTime,
    cuEventDestroy: FnCuEventDestroyV2,
    cuMemGetInfo: Option<FnCuMemGetInfoV2>,
    cuModuleUnload: Option<FnCuModuleUnload>,
    cuStreamDestroy: Option<FnCuStreamDestroyV2>,
    cuCtxDestroy: Option<FnCuCtxDestroyV2>,
}

unsafe impl Send for CudaDriver {}
unsafe impl Sync for CudaDriver {}

fn check(res: CUresult, op: &str) -> Result<(), String> {
    if res == 0 {
        Ok(())
    } else {
        Err(format!("CUDA driver call `{op}` failed with CUresult={res}"))
    }
}

unsafe fn load_sym<T>(lib: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).unwrap();
    let ptr = libc::dlsym(lib, cname.as_ptr());
    if ptr.is_null() {
        return Err(format!("dlsym({name}) returned null"));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

unsafe fn load_sym_opt<T>(lib: *mut c_void, name: &str) -> Option<T> {
    let cname = CString::new(name).unwrap();
    let ptr = libc::dlsym(lib, cname.as_ptr());
    if ptr.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy(&ptr))
    }
}

impl CudaDriver {
    pub fn init(device_ordinal: i32) -> Result<Self, String> {
        unsafe {
            let candidates = [
                "libcuda.so.1",
                "/host-nvidia-libs/libcuda.so.1",
                "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
                "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
                "/usr/lib/libcuda.so.1",
            ];
            let mut lib: *mut c_void = ptr::null_mut();
            let mut last_err = String::new();
            for c in candidates {
                let cs = CString::new(c).unwrap();
                lib = libc::dlopen(cs.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL);
                if !lib.is_null() {
                    break;
                }
                let err_ptr = libc::dlerror();
                if !err_ptr.is_null() {
                    last_err = CStr::from_ptr(err_ptr).to_string_lossy().into_owned();
                }
            }
            if lib.is_null() {
                return Err(format!("Failed to dlopen libcuda.so.1: {last_err}"));
            }

            let cuInit: FnCuInit = load_sym(lib, "cuInit")?;
            let cuDriverGetVersion: FnCuDriverGetVersion = load_sym(lib, "cuDriverGetVersion")?;
            let cuDeviceGet: FnCuDeviceGet = load_sym(lib, "cuDeviceGet")?;
            let cuDeviceGetName: FnCuDeviceGetName = load_sym(lib, "cuDeviceGetName")?;
            let cuDeviceGetAttribute: FnCuDeviceGetAttribute =
                load_sym(lib, "cuDeviceGetAttribute")?;
            let cuCtxCreate: FnCuCtxCreateV2 = load_sym(lib, "cuCtxCreate_v2")?;
            let cuCtxSetCurrent: FnCuCtxSetCurrent = load_sym(lib, "cuCtxSetCurrent")?;
            let cuMemAlloc: FnCuMemAllocV2 = load_sym(lib, "cuMemAlloc_v2")?;
            let cuMemFree: FnCuMemFreeV2 = load_sym(lib, "cuMemFree_v2")?;
            let cuMemcpyHtoD: FnCuMemcpyHtoDV2 = load_sym(lib, "cuMemcpyHtoD_v2")?;
            let cuMemcpyDtoH: FnCuMemcpyDtoHV2 = load_sym(lib, "cuMemcpyDtoH_v2")?;
            let cuMemcpyHtoDAsync: FnCuMemcpyHtoDAsyncV2 =
                load_sym(lib, "cuMemcpyHtoDAsync_v2")?;
            let cuMemcpyDtoHAsync: FnCuMemcpyDtoHAsyncV2 =
                load_sym(lib, "cuMemcpyDtoHAsync_v2")?;
            let cuModuleLoadDataEx: FnCuModuleLoadDataEx = load_sym(lib, "cuModuleLoadDataEx")?;
            let cuModuleGetFunction: FnCuModuleGetFunction =
                load_sym(lib, "cuModuleGetFunction")?;
            let cuLaunchKernel: FnCuLaunchKernel = load_sym(lib, "cuLaunchKernel")?;
            let cuCtxSynchronize: FnCuCtxSynchronize = load_sym(lib, "cuCtxSynchronize")?;
            let cuStreamCreate: FnCuStreamCreate = load_sym(lib, "cuStreamCreate")?;
            let cuStreamSynchronize: FnCuStreamSynchronize =
                load_sym(lib, "cuStreamSynchronize")?;
            let cuEventCreate: FnCuEventCreate = load_sym(lib, "cuEventCreate")?;
            let cuEventRecord: FnCuEventRecord = load_sym(lib, "cuEventRecord")?;
            let cuEventSynchronize: FnCuEventSynchronize = load_sym(lib, "cuEventSynchronize")?;
            let cuEventElapsedTime: FnCuEventElapsedTime = load_sym(lib, "cuEventElapsedTime")?;
            let cuEventDestroy: FnCuEventDestroyV2 = load_sym(lib, "cuEventDestroy_v2")?;

            // Optional CUDA Graph API (CUDA 11.4+ drivers)
            let cuStreamBeginCapture: Option<FnCuStreamBeginCaptureV2> =
                load_sym_opt(lib, "cuStreamBeginCapture_v2");
            let cuStreamEndCapture: Option<FnCuStreamEndCapture> =
                load_sym_opt(lib, "cuStreamEndCapture");
            let cuGraphInstantiateWithFlags: Option<FnCuGraphInstantiateWithFlags> =
                load_sym_opt(lib, "cuGraphInstantiateWithFlags");
            let cuGraphLaunch: Option<FnCuGraphLaunch> = load_sym_opt(lib, "cuGraphLaunch");
            let cuGraphDestroy: Option<FnCuGraphDestroy> = load_sym_opt(lib, "cuGraphDestroy");
            let cuGraphExecDestroy: Option<FnCuGraphExecDestroy> =
                load_sym_opt(lib, "cuGraphExecDestroy");
            let cuMemGetInfo: Option<FnCuMemGetInfoV2> =
                load_sym_opt(lib, "cuMemGetInfo_v2");
            let cuModuleUnload: Option<FnCuModuleUnload> =
                load_sym_opt(lib, "cuModuleUnload");
            let cuStreamDestroy: Option<FnCuStreamDestroyV2> =
                load_sym_opt(lib, "cuStreamDestroy_v2");
            let cuCtxDestroy: Option<FnCuCtxDestroyV2> =
                load_sym_opt(lib, "cuCtxDestroy_v2");

            check(cuInit(0), "cuInit")?;
            let mut driver_version: c_int = 0;
            check(cuDriverGetVersion(&mut driver_version), "cuDriverGetVersion")?;
            let mut dev: CUdevice = 0;
            check(cuDeviceGet(&mut dev, device_ordinal), "cuDeviceGet")?;

            let mut name_buf = [0 as c_char; 256];
            check(
                cuDeviceGetName(name_buf.as_mut_ptr(), name_buf.len() as c_int, dev),
                "cuDeviceGetName",
            )?;
            let name = CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .into_owned();

            let mut cc_major = 0;
            let mut cc_minor = 0;
            let mut sm_count = 0;
            check(
                cuDeviceGetAttribute(
                    &mut cc_major,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    dev,
                ),
                "cc_major",
            )?;
            check(
                cuDeviceGetAttribute(
                    &mut cc_minor,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    dev,
                ),
                "cc_minor",
            )?;
            check(
                cuDeviceGetAttribute(&mut sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev),
                "sm_count",
            )?;

            let mut ctx: CUcontext = ptr::null_mut();
            check(cuCtxCreate(&mut ctx, 0, dev), "cuCtxCreate_v2")?;
            let mut stream: CUstream = ptr::null_mut();
            check(cuStreamCreate(&mut stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate")?;

            Ok(Self {
                _lib: lib,
                ctx,
                stream,
                info: DeviceInfo {
                    name,
                    driver_version,
                    cc_major,
                    cc_minor,
                    sm_count,
                },
                cuCtxSetCurrent,
                cuMemAlloc,
                cuMemFree,
                cuMemcpyHtoD,
                cuMemcpyDtoH,
                cuMemcpyHtoDAsync,
                cuMemcpyDtoHAsync,
                cuModuleLoadDataEx,
                cuModuleGetFunction,
                cuLaunchKernel,
                cuCtxSynchronize,
                cuStreamSynchronize,
                cuStreamBeginCapture,
                cuStreamEndCapture,
                cuGraphInstantiateWithFlags,
                cuGraphLaunch,
                cuGraphDestroy,
                cuGraphExecDestroy,
                cuEventCreate,
                cuEventRecord,
                cuEventSynchronize,
                cuEventElapsedTime,
                cuEventDestroy,
                cuMemGetInfo,
                cuModuleUnload,
                cuStreamDestroy,
                cuCtxDestroy,
            })
        }
    }

    pub fn supports_graphs(&self) -> bool {
        self.cuStreamBeginCapture.is_some()
            && self.cuStreamEndCapture.is_some()
            && self.cuGraphInstantiateWithFlags.is_some()
            && self.cuGraphLaunch.is_some()
    }

    pub fn bind_current_thread(&self) -> Result<(), String> {
        unsafe { check((self.cuCtxSetCurrent)(self.ctx), "cuCtxSetCurrent") }
    }

    pub fn alloc(&self, bytes: usize) -> Result<CUdeviceptr, String> {
        let mut ptr: CUdeviceptr = 0;
        unsafe { check((self.cuMemAlloc)(&mut ptr, bytes.max(16)), "cuMemAlloc_v2")? };
        Ok(ptr)
    }

    pub fn mem_free(&self, ptr: CUdeviceptr) {
        if ptr != 0 {
            unsafe {
                let _ = (self.cuMemFree)(ptr);
            }
        }
    }

    pub fn unload_module(&self, module: CUmodule) {
        if !module.is_null() {
            if let Some(f) = self.cuModuleUnload {
                unsafe {
                    let _ = f(module);
                }
            }
        }
    }

    pub fn mem_info(&self) -> Option<(u64, u64)> {
        let f = self.cuMemGetInfo?;
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        let res = unsafe { f(&mut free_b, &mut total_b) };
        if res == 0 && total_b > 0 {
            Some((total_b.saturating_sub(free_b) as u64, total_b as u64))
        } else {
            None
        }
    }

    pub fn copy_htod(&self, dst: CUdeviceptr, src: &[u8]) -> Result<(), String> {
        unsafe {
            check(
                (self.cuMemcpyHtoD)(dst, src.as_ptr() as *const c_void, src.len()),
                "cuMemcpyHtoD_v2",
            )
        }
    }

    pub fn copy_dtoh(&self, dst: &mut [u8], src: CUdeviceptr) -> Result<(), String> {
        unsafe {
            check(
                (self.cuMemcpyDtoH)(dst.as_mut_ptr() as *mut c_void, src, dst.len()),
                "cuMemcpyDtoH_v2",
            )
        }
    }

    pub fn copy_htod_async(&self, dst: CUdeviceptr, src: &[u8]) -> Result<(), String> {
        unsafe {
            check(
                (self.cuMemcpyHtoDAsync)(
                    dst,
                    src.as_ptr() as *const c_void,
                    src.len(),
                    self.stream,
                ),
                "cuMemcpyHtoDAsync_v2",
            )
        }
    }

    pub fn copy_dtoh_async(&self, dst: &mut [u8], src: CUdeviceptr) -> Result<(), String> {
        unsafe {
            check(
                (self.cuMemcpyDtoHAsync)(
                    dst.as_mut_ptr() as *mut c_void,
                    src,
                    dst.len(),
                    self.stream,
                ),
                "cuMemcpyDtoHAsync_v2",
            )
        }
    }

    pub fn load_ptx(&self, ptx: &str) -> Result<CUmodule, String> {
        let c_ptx = CString::new(ptx).map_err(|e| format!("PTX interior NUL: {e}"))?;
        let mut err_buf = vec![0u8; 16384];
        let mut info_buf = vec![0u8; 4096];
        let err_sz = err_buf.len();
        let info_sz = info_buf.len();

        let mut opts = [
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_INFO_LOG_BUFFER,
            CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
        ];
        let mut vals: [*mut c_void; 4] = [
            err_buf.as_mut_ptr() as *mut c_void,
            err_sz as *mut c_void,
            info_buf.as_mut_ptr() as *mut c_void,
            info_sz as *mut c_void,
        ];

        let mut module: CUmodule = ptr::null_mut();
        let res = unsafe {
            (self.cuModuleLoadDataEx)(
                &mut module,
                c_ptx.as_ptr() as *const c_void,
                opts.len() as c_uint,
                opts.as_mut_ptr(),
                vals.as_mut_ptr(),
            )
        };
        if res != 0 {
            let err_str = unsafe { CStr::from_ptr(err_buf.as_ptr() as *const c_char) }
                .to_string_lossy()
                .into_owned();
            return Err(format!(
                "Host driver PTX JIT failed (CUresult={res}):\n{err_str}"
            ));
        }
        Ok(module)
    }

    pub fn get_function(&self, module: CUmodule, name: &str) -> Result<CUfunction, String> {
        let cname = CString::new(name).unwrap();
        let mut func: CUfunction = ptr::null_mut();
        unsafe {
            check(
                (self.cuModuleGetFunction)(&mut func, module, cname.as_ptr()),
                &format!("cuModuleGetFunction({name})"),
            )?;
        }
        Ok(func)
    }

    pub fn launch(
        &self,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        unsafe {
            check(
                (self.cuLaunchKernel)(
                    func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    shared_bytes,
                    self.stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel",
            )
        }
    }

    pub fn sync_stream(&self) -> Result<(), String> {
        unsafe { check((self.cuStreamSynchronize)(self.stream), "cuStreamSynchronize") }
    }

    pub fn capture_graph<F: FnOnce() -> Result<(), String>>(
        &self,
        record_fn: F,
    ) -> Result<CUgraphExec, String> {
        let begin = self.cuStreamBeginCapture.ok_or("No cuStreamBeginCapture_v2")?;
        let end = self.cuStreamEndCapture.ok_or("No cuStreamEndCapture")?;
        let inst = self
            .cuGraphInstantiateWithFlags
            .ok_or("No cuGraphInstantiateWithFlags")?;

        unsafe {
            check(begin(self.stream, CU_STREAM_CAPTURE_MODE_RELAXED), "cuStreamBeginCapture_v2")?;
        }
        let rec_res = record_fn();
        let mut graph: CUgraph = ptr::null_mut();
        let end_res = unsafe { end(self.stream, &mut graph) };
        rec_res?;
        check(end_res, "cuStreamEndCapture")?;

        let mut exec: CUgraphExec = ptr::null_mut();
        let inst_res = unsafe { inst(&mut exec, graph, 0) };
        if let Some(destroy) = self.cuGraphDestroy {
            unsafe {
                let _ = destroy(graph);
            }
        }
        check(inst_res, "cuGraphInstantiateWithFlags")?;
        Ok(exec)
    }

    pub fn launch_graph(&self, exec: CUgraphExec) -> Result<(), String> {
        let launch = self.cuGraphLaunch.ok_or("No cuGraphLaunch")?;
        unsafe { check(launch(exec, self.stream), "cuGraphLaunch") }
    }

    pub fn destroy_graph_exec(&self, exec: CUgraphExec) {
        if !exec.is_null() {
            if let Some(d) = self.cuGraphExecDestroy {
                unsafe {
                    let _ = d(exec);
                }
            }
        }
    }

    pub fn time_ms<F: FnMut() -> Result<(), String>>(
        &self,
        iters: usize,
        mut f: F,
    ) -> Result<f32, String> {
        let mut start: CUevent = ptr::null_mut();
        let mut stop: CUevent = ptr::null_mut();
        unsafe {
            check((self.cuEventCreate)(&mut start, 0), "cuEventCreate")?;
            check((self.cuEventCreate)(&mut stop, 0), "cuEventCreate")?;
            check((self.cuEventRecord)(start, self.stream), "cuEventRecord")?;
        }
        for _ in 0..iters {
            f()?;
        }
        let mut ms = 0.0f32;
        unsafe {
            check((self.cuEventRecord)(stop, self.stream), "cuEventRecord")?;
            check((self.cuEventSynchronize)(stop), "cuEventSynchronize")?;
            check(
                (self.cuEventElapsedTime)(&mut ms, start, stop),
                "cuEventElapsedTime",
            )?;
            let _ = (self.cuEventDestroy)(start);
            let _ = (self.cuEventDestroy)(stop);
        }
        Ok(ms / (iters as f32))
    }
}

impl Drop for CudaDriver {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.cuCtxSetCurrent)(self.ctx);
            let _ = (self.cuStreamSynchronize)(self.stream);
            if let Some(sd) = self.cuStreamDestroy {
                if !self.stream.is_null() {
                    let _ = sd(self.stream);
                }
            }
            if let Some(cd) = self.cuCtxDestroy {
                if !self.ctx.is_null() {
                    let _ = cd(self.ctx);
                }
            }
        }
    }
}
