use cudarc::nvrtc::compile_ptx;
use cudarc::driver::CudaSlice;
use cudarc::driver::{CudaContext, CudaFunction, DriverError, LaunchConfig, PushKernelArg};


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
    println!("Before launch, x_host is {:?}", x_host);
    println!("Before launch, u_host is {:?}", u_host);

    let mut x_dev = stream.clone_htod(&x_host)?;
    let mut u_dev = stream.clone_htod(&u_host)?;
    let force_dev = stream.clone_htod(&force_host)?;
    let m_dev = stream.clone_htod(&m_host)?;
    let n_dev = stream.clone_htod(&n_host)?;
    let dt_dev = stream.clone_htod(&dt_host)?;

    // println!("Copied in {:?}", start.elapsed());

    let mut launch = stream.launch_builder(&f);
    let n = n_host[0] as u32;
    let cfg = LaunchConfig::for_num_elems(n);
    launch.arg(&mut x_dev);
    launch.arg(&mut u_dev);
    launch.arg(&force_dev);
    launch.arg(&m_dev);
    launch.arg(&n_dev);
    launch.arg(&dt_dev);
    unsafe { launch.launch(cfg) }?;

    stream.memcpy_dtoh(&x_dev, &mut x_host)?;
    stream.memcpy_dtoh(&u_dev, &mut u_host)?;

    println!("============================");
    println!("After launch, x_host is {:?}", x_host);
    println!("After launch, u_host is {:?}", u_host);

    Ok(())
}
