use cudarc::driver::CudaSlice;
use cudarc::driver::{CudaContext, CudaFunction, DriverError, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;
use cudarc::driver::{CudaModule, CudaStream, DevicePtr};
use cudarc::nvrtc::CompileOptions;

use clow::prelude::ClowStream;
use clow::prelude::ClowPointable;

use std::fs;
use std::sync::Arc;

const PTX_SRC: &str = "
extern \"C\" __global__
void stage1(
    double* x,
    double* u,
    const double* force,
    const double* m,
    const unsigned int* n,
    const double* dt
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int N = n[0];
    if (i >= N) return;

    if (m[i] <= 0.0) return;
    double inv_m = 1.0 / m[i];
    u[i] += (*dt) * force[i] * inv_m;
    x[i] += (*dt) * u[i];
}
";

fn main() -> Result<(), DriverError> {
    let start = std::time::Instant::now();
    let ptx = compile_ptx(PTX_SRC).unwrap();
    // println!("Compilation succeeded in {:?}", start.elapsed());

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    // println!("Built in {:?}", start.elapsed());

    let module = ctx.load_module(ptx)?;
    let f = module.load_function("stage1")?;
    // println!("Loaded in {:?}", start.elapsed());

    let mut x_host = [1.0f64, 2.0, 3.0, 4.0];
    let mut u_host = [1.0f64, 2.0, 3.0, 4.0];
    let force_host = [1.0f64, 2.0, 3.0, 4.0];
    let m_host = [1.0f64, 2.0, 3.0, 4.0];
    let n_host = [4];
    let dt_host = [0.1];

    println!("Before launch x {:?}", x_host);
    println!("Before launch u {:?}", u_host);

    // --- Clow buffers ---
    let mut x_dev = stream.clow_clone_htod(&x_host)?;
    let mut u_dev = stream.clow_clone_htod(&u_host)?;
    let force_dev = stream.clow_clone_htod(&force_host)?;
    let m_dev = stream.clow_clone_htod(&m_host)?;
    let n_dev = stream.clow_clone_htod(&n_host)?;
    let dt_dev = stream.clow_clone_htod(&dt_host)?;

    // --- get device pointers ---
    let x_ptr = x_dev.as_device_ptr();
    let u_ptr = u_dev.as_device_ptr();
    let force_ptr = force_dev.as_device_ptr();
    let m_ptr = m_dev.as_device_ptr();
    let n_ptr = n_dev.as_device_ptr();
    let dt_ptr = dt_dev.as_device_ptr();

    let mut launch = stream.launch_builder(&f);

    launch.arg(&x_ptr);
    launch.arg(&u_ptr);
    launch.arg(&force_ptr);
    launch.arg(&m_ptr);
    launch.arg(&n_ptr);
    launch.arg(&dt_ptr);

    let n = n_host[0] as u32;
    let cfg = LaunchConfig::for_num_elems(n);

    // --- manual synchronization ---
    let ev = stream.record_event(None)?;

    unsafe {
        launch.launch(cfg)?;
    }

    stream.wait(&ev)?;

    // --- copy back ---
    let x_host = stream.clow_clone_dtoh(&x_dev)?;
    let u_host = stream.clow_clone_dtoh(&u_dev)?;

    println!("======================");
    println!("After launch x {:?}", x_host);
    println!("After launch u {:?}", u_host);

    Ok(())
}
