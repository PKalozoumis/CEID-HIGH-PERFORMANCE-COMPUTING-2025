# 🌐 CEID-HIGH-PERFORMANCE-COMPUTING-2025

This project was made for the **9th semester** undergraduate elective course **"Software & Programming of High Performance Systems"** of the **Computer Engineering & Informatics Department (CEID), University of Patras**.

This repository contains **three lab exercises** focused on parallel and high-performance computing using compiler optimizations, MPI, OpenMP, SIMD intrinsics, GPU offloading, and Python multiprocessing.

# Contents
This repository is organized into parts reflecting the various experiments 

## OpenMP & MPI (`part1/ask1`)

- A **custom implementation of `MPI_Exscan`** using point-to-point communication.
Each process waits to receive the result of the previous one, in ascending order of rank.

- Another implementation of `MPI_Exscan` that supports a **hybrid MPI + OpenMP environment**. Each process has threads that participate in Exscan, before sending the final result to the next process.

- Generation of a **random `NxNxN` matrix** that is stored in a binary file using **MPI I/O**, on the aforementioned hybrid programming model. A header which includes the number of processes, threads and the write size of each thread is also written on the file to ensure a predictable read.

- A second implementation of the above, where each thread's local data is **compressed using ZFP** before writing.

<p align="center">
  <img src="README_ASSETS/exscan.png" width="60%" />
</p>

## Parallel Parametric Search in Machine Learning (`part1/ask2`)

- A serial implementation of the **Grid Search** algorithm in Python, which explores and evaluates different combinations of neural network parameters to identify the best one

- Parallel implementations using the following approaches:

  - **Python's multiprocessing pool**
  - **MPI futures**
  - A custom implementation of the **Master-Worker** model using **MPI**

- All of the above are compared in terms of performance

<p align="center">
  <img src="README_ASSETS/p1.png" width="95%" />
</p>

## Vectorization (`part2/weno5`)

The goal of this part is to provide a speedup to a serial implementation of the Fifth-order Weighted Essentially Non-Oscillatory (WENO) scheme, a numerical method for solving hyperbolic partial differential equations. 

As its calculation involves vector operations, with no dependencies between vector positions, the most natural way to parallelize it is SIMD (Single Instruction Multiple Data) through various vectorization approaches:

- Inline **GCC optimization pragmas**, compiled with `-O1` (`weno.h`)

- **OpenMP SIMD** pragmas, compiled with `-O1` (`weno_simd.c`)

-  **AVX/SSE intrinsics**, using registers of 512 bits (AVX-512) (`weno_avx.c`)

Additionally, there is a **benchmark program** (`bench.c`) that launches all implementations, receives their results through **shared memory**, and compares times. A similar Python script launches the benchmark to visualize the times on a **figure**.

## CUDA (`part2/cuda`)

- Complex matrix multiplication utilizing the GPU through **CUDA**

- **Two implementations**: a naive implementation that uses multiple kernels, and a faster one using only one

- A Python program runs the GPU and CPU implementations for multiple matrix sizes, gathers the results through shared memory and compares them with figures

<p align="center">
  <img src="README_ASSETS/gpu.png" width="95%" />
</p>


## OPENMP and GPUs (`part3`)

- Complex matrix multiplication using **OpenMP's GPU offloading**

- **Comparison** with an equivalent CPU-based implementation

<p align="center">
  <img src="README_ASSETS/gpuomp.png" width="95%" />
</p>

# Setup

First, clone this repository and enter the directory. Note that this project uses `zfp` as a dependency, which has its own repository. To clone both repositories simultaneously, run the following command:
```bash
git clone --recurse-submodules https://github.com/PKalozoumis/CEID-HIGH-PERFORMANCE-COMPUTING-2025.git

cd CEID-HIGH-PERFORMANCE-COMPUTING-2025
```

As this project combines many different HPC techniques, there is a lot of setup involved, so get ready.

## Python
Python scripts are used as "drivers" that run our C programs to evaluate their performance and create figures.

This project uses uv for Python dependencies. It is highly recommended that you install it first by following the [official instructions](https://docs.astral.sh/uv/getting-started/installation/#__tabbed_1_1).

Once installed, create the virtual environment. This will download Python 3.12, if you don't have it already, and install all the required packages:
```shell
uv sync
```

Remember to activate the environment:
```shell
source .venv/bin/activate
```

## C
Install `build-essential`, as it includes GCC and Make which we need to compile C code:
```shell
sudo apt update
sudo apt install build-essential
```

Verify your installation like so:
```shell
gcc --version
make --version
```

## Getting the ZFP library
Part of this project uses [ZFP](https://github.com/llnl/ZFP) to compress a 3-dimensional floating-point matrix. If you recursed submodules when cloning this repo, you should have a `zfp` folder on the base directory. If not, simply run the following command:

```shell
git submodule update --init --recursive
```

## OpenMP & MPI
Since you already have `gcc` installed, OpenMP is a feature of the compiler that can be enabled with a flag and does not need a separate installation.

MPI itself is a standard, which means it can have many different implementations. The most widely used implementation is MPICH, which you can install like so:
```shell
sudo apt install mpich
```
Programs that use MPI need to be compiled and executed using its special compiler and runtime. Verify your installation by ensuring the following commands work:

```shell
mpicc --version
mpiexec --version
```

For GPU offloading with OpenMP, install the following package, which includes a GCC compiler meant to target your GPU. The package should match your current GCC version:

```shell
# Example for GCC 15
sudo apt install gcc-15-offload-nvptx
```

To ensure that offloading works in the future, run your executables with mandatory offloading:
```shell
# libgomp: OMP_TARGET_OFFLOAD is set to MANDATORY, but device cannot be used for offloading
OMP_TARGET_OFFLOAD=MANDATORY <executable>
```
## Check CPU flags
One of the experiments uses SIMD intrinsics to utilize our CPU's vector registers. Modern CPU's can have vector registers of size 128, 256 and even 512 bits, as shown below:

| ISA | Register width|
|---|---|
| SSE | 128-bit |
| AVX / AVX2 | 256-bit |
| AVX-512 | 512-bit |

However, not all CPU's support these. You can find out your hardware capabilities by examining the flags with `lscpu`:

```shell
lscpu
```

You want to look for flags that relate to SSE/AVX. Below we can see that 128 and 256-bit vectors are supported, but not 512. Our implementation in `part2/weno5` uses 512-bit vectors, so this machine cannot run that code.

<p align="center">
  <img src="README_ASSETS/avx.png" width="100%" />
</p>

## CUDA Toolkit
Oh boy

CUDA is an API that allows C programs to utilize NVIDIA GPUs for general-purpose computing. It is supported by both Windows and Linux, but for the former the recommended approach is to run it through WSL. The [official instructions](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html) for Linux can be found here.

Now follows an abridged version of those instruction.

Before attempting to install CUDA, we must first check our GPU's **compute capability**. This is essentially a version number that indicates our GPU's hardware capabilities (e.g. CUDA architecture). Consult NVIDIA's [official list](https://developer.nvidia.com/cuda/gpus) for your compute capability. 

> [!TIP]
> Your GPU could be supported, but still not show up on the list. In that case, look up its compute capability elsewhere

> [!NOTE]
> This list only shows the compute capabilities that are still supported by the latest CUDA toolkit. Legacy GPU's can also be found [here](https://developer.nvidia.com/cuda/gpus/legacy)

Then, we want to verify that our compute capability is supported by the latest CUDA toolkit (currently 13.5) by looking at the [support matrix](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/support-matrix.html).

For example, here is the information I could gather about my GPU, which tells me that I can use CUDA safely:

| Property | Value |
|---|---|
| GPU | GeForce GTX 1660 Ti |
| Compute capability | 7.5 (`sm_75`) |
| Architecture | Turing (chip TU116, released Feb 2019) |
| Supported CUDA Toolkit versions | 10.0 and later: 10.x, 11.x, 12.x, and 13.x |

Next, update your NVIDIA drivers to the latest version. This varies depending on the OS.

- On Windows, for example, simply install the latest GeForce Game Ready drivers from the NVIDIA app **(and NEVER install any drivers inside WSL)**.

Now you can download the CUDA Toolkit from the [official site](https://developer.nvidia.com/cuda-downloads):
- Choose `Linux` as your OS (even in the case of Windows + WSL), select your architecture and distribution and finally, the installer type

- For Ubuntu, the most convenient option is `deb(network)`, as it will download and install the required packages through APT

- The commands should look like the following:

  ```shell
  wget https://developer.download.nvidia.com/compute/cuda/repos/debian13/x86_64/cuda-keyring_1.1-1_all.deb
  sudo dpkg -i cuda-keyring_1.1-1_all.deb
  sudo apt-get update
  sudo apt-get -y install cuda-toolkit-13-5
  ```

Finally, perform the [post-install actions](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#post-installation-actions):

- Verify that the CUDA installation directory exists:

  ```shell
  ls /usr/local/cuda-13.5
  ```

- Set the value of `CUDA_HOME` to that directory by adding the following line to you `.bashrc`:

  ```shell
  export CUDA_HOME=/usr/local/cuda-12.3
  ```

- Add `CUDA_HOME/bin` to `PATH` by adding the following line to your `.bashrc`:

  ```shell
  export PATH=${PATH}:${CUDA_HOME}/bin
  ```

- Open a new terminal window and verify that `nvcc`, the CUDA compiler, is in `PATH`:

  ```shell
  #Should print /usr/local/cuda-13.5/bin/nvcc
  which nvcc
  ```

- Verify that the dynamic linker can find CUDA libraries:
  ```shell
  ldconfig -p | grep -E 'libcuda.so|libcudart.so'
  ```

> [!TIP]
> If there is a linker problem in WSL, know that WSL2 automatically exposes these libraries from Windows under a specific path, usually `/usr/lib/wsl/lib`. Check that `libcuda.so` is present, and if so, add this path to the `LD_LIBRARY_PATH`. This problem may occur if you use the `runfile` install method.

# How to Run

For every part that involves C/CUDA code, there is a respective Makefile. Simply go into the appropriate directory and write the following to compile:
```shell
make
```

Also note that any programs, both C and Python, that use MPI should be run using `mpiexec`. In that case, we can pass the number of processes using the `-n` parameter:

```shell
# Run with 6 processes
mpiexec -n 6 <program>
```

## `part1/ask1`

Run a demo of our custom exscan:

```shell
mpiexec -n 6 ./ask1a
```

Run a demo of hybrid exscan:

```shell
# Give number of threads per process as a parameter (e.g. 2)
mpiexec -n 6 ./ask1b 2
```

Run MPI I/O demo, with 3D matrices of equal size across threads
```shell
# First parameter is number of threads per process (e.g. 6)
# Second parameter is dimension of the 3D matrix (e.g. 500)
mpiexec -n 6 ./ask1c 2 500
```

Run MPI I/O with compressed 3D matrices and variable sizes across threads
```shell
# First parameter is number of threads per process (e.g. 6)
# Second parameter is dimension of the 3D matrix (e.g. 500)
mpiexec -n 6 ./ask1d 2 500
```

## `part1/ask2`

Run multiprocessing pool:
```shell
# Pass number of parallel processes as a parameter (e.g. 6). Defaults to 4
python gs_parallel_pool.py 6
```

Run master-worker model:
```shell
mpiexec -n 6 python gs_parallel_mpi.py
```

Run MPI futures:
```shell
mpiexec -n 6 python gs_parallel_futures.py
```

Run all custom-parameter tests that are defined in `tests.json`:
```shell
python gs_test.py
```

Compare implementations and create plots:
```shell
python plot.py
```

## `part2/weno5`

Start the benchmark, which executes and compares all vectorization implementations:
```shell
./bench
```

Run the plotting script, which runs the benchmark and visualizes the results:
```shell
python plot.py
```

## `part3`

Run the OpenMP GPU implementation of complex matrix multiplication

```shell
# Give dimension of matrices (e.g. 1500)
# OMP_TARGET_OFFLOAD is not required, but it helps
# verify that offloading is successful
OMP_TARGET_OFFLOAD=MANDATORY ./gpu_omp 1500
```

Run the plotting script, which runs the CPU and GPU for various matrix sizes:
```shell
python plot.py
```

# Team Members
This project was a collaborative effort, and we had a lot of fun working on it.

<table align="center">
  <tr>
    <td align="center">
      <a href="https://github.com/PKalozoumis">
        <img src="https://github.com/PKalozoumis.png" width="80" alt="PKalozoumis"/>
        <br/>
        <b>PKalozoumis</b>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/dimstasinos">
        <img src="https://github.com/dimstasinos.png" width="80" alt="dimstasinos"/>
        <br/>
        <b>dimstasinos</b>
      </a>
    </td>
  </tr>
</table>
