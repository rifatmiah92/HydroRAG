# Hardware, Operating System, & Software Environment Specification
## Technical Provenance for Computational Latency & Real-Time Operational Evaluation

---

### Executive Overview

To guarantee exact reproducibility of all computational benchmarks reported in **Prompt 20** (`LATENCY_RESULTS.csv` and `WARNING_SYSTEM_VALIDATION.md`), this document details the host hardware architecture, operating system configuration, threading model, and software library stack.

All latency measurements reflect **pure CPU execution** on consumer-accessible commodity workstation hardware without discrete GPU acceleration. This demonstrates the feasibility of deploying HydroRAG in low-power hydrological field stations, regional disaster management emergency operating centers (EOCs), and edge micro-servers.

---

## 1. Hardware Architecture Specification

| Component | Specification Attribute | Technical Details |
| :--- | :--- | :--- |
| **Processor (CPU)** | **Model** | **AMD Ryzen 7 PRO 5850U with Radeon Graphics** |
| | Architecture / Microarchitecture | Zen 3 (Cezanne / x86_64) |
| | Physical CPU Cores | 8 Physical Cores |
| | Logical Processing Threads | 16 Logical Threads (Simultaneous Multi-Threading enabled) |
| | Base Clock Frequency | 1.90 GHz |
| | Maximum Boost Clock | Up to 4.40 GHz |
| | Fabrication Process | TSMC 7nm FinFET |
| | L1 Cache | 512 KB (32 KB instruction + 32 KB data per core) |
| | L2 Cache | 4.0 MB (512 KB per core) |
| | L3 Unified Cache | 16.0 MB Shared Monolithic L3 Cache |
| **System Memory (RAM)** | Total Physical Memory | **15.31 GB DDR4** (16,439,058,432 bytes) |
| | Available Physical Memory | ~8.45 GB uncommitted at benchmark start |
| | Memory Channel Architecture | Dual-Channel Configuration |
| | Virtual / Paging Memory | 19.31 GB Committed |
| **Hardware Accelerator** | GPU / NPU Status | **None (Pure CPU Execution)** |
| | CUDA Availability | `torch.cuda.is_available() == False` |
| | Execution Device | `cpu` |
| **Storage Subsystem** | Disk Interface | High-Speed NVMe PCIe M.2 Solid State Drive |
| | File System | NTFS with 4KB sector allocation |

---

## 2. Operating System & Platform Configuration

| Environment Layer | Attribute | Configured State |
| :--- | :--- | :--- |
| **Operating System** | Platform Name | **Microsoft Windows 11 Pro** |
| | OS Release / Edition | Windows 11 (64-bit) |
| | Exact OS Kernel Version | `10.0.26300` |
| | System Architecture | `AMD64` (Little-Endian) |
| **Power Management** | Windows Power Profile | High Performance / AC Power Plugged In |
| | Processor Thermal State | Constant thermal ceiling; no throttling observed across warm-ups |
| **Threading Model** | PyTorch Thread Allocation | `torch.get_num_threads() == 8` |
| | OpenMP / MKL Threads | OpenMP enabled (`OMP_NUM_THREADS = 8`) |
| | BLAS / LAPACK Engine | OpenBLAS / Scipy optimized x86_64 kernel |

---

## 3. Python Runtime & Core Dependency Versions

The benchmarking environment uses a hermetic Python virtual environment managed by `uv`:

| Software Package | Version | Provenance / Role |
| :--- | :---: | :--- |
| **Python Runtime** | **3.12.16** | `MSC v.1944 64 bit (AMD64)`, Main distribution (Nov 11 2026) |
| **PyTorch** | **2.15.0+cpu** | Neural forward passes (HydroRAGNet, Deep MLP, Kratzert LSTM) |
| **Scikit-learn** | **1.9.1** | Tree ensembles (Extra Trees, HGB), linear models (Ridge, OLS), preprocessing |
| **SciPy** | **1.18.1** | Newey-West spectral variance, Diebold-Mariano $t$-distribution, Wilcoxon tests |
| **NumPy** | **2.5.5** | High-performance vectorized Moving-Block Bootstrap and array transformations |
| **Pandas** | **3.1.1** | Time series filtering, rolling window aggregations, master tabular export |
| **Matplotlib** | **3.10.8** | Publication-quality 300 DPI vector graphic renderings |

---

## 4. Benchmarking Methodology & Timing Protocol

To prevent transient CPU frequency scaling artifacts, cold-cache page faults, and operating system context-switching noise:

1. **High-Resolution Monotonic Timer**:
   All latency intervals are recorded using `time.perf_counter()`, which leverages the Windows High-Resolution Performance Counter (`QueryPerformanceCounter`) with nanosecond-level clock precision ($< 100$ ns resolution).
2. **Warm-Up Phase**:
   Exactly **100 warm-up runs** are executed across all pipeline components before recording metrics. This ensures:
   - Dynamic library JIT compilation and PyTorch graph caches are fully populated.
   - CPU clock frequencies ramp up to maximum boost state ($3.8 - 4.4$ GHz).
   - CPU L1/L2/L3 caches and memory buffers achieve thermal and computational equilibrium.
3. **Statistical Sample Size**:
   Exactly **1,000 timed evaluations** are recorded per component on authentic, representative samples from USGS and international river basins.
4. **Reported Distributional Metrics**:
   - **Mean**: Arithmetic average execution latency.
   - **Standard Deviation (SD)**: Jitter and execution variance.
   - **Median (P50)**: Typical real-time response time unaffected by operating system interrupts.
   - **95th Percentile (P95)**: Upper-bound tail latency critical for real-time SLA contracts.
   - **Minimum / Maximum**: Total dynamic range of execution times.
5. **Separation of Computation vs. Telemetry**:
   Network acquisition latencies (e.g., USGS NWIS REST API polling or satellite meteorology ingest: typically $250 - 1,500$ ms over HTTP/TLS) are strictly isolated from local algorithmic execution latency.
