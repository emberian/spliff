# Linux CPU, Vulkan and XDNA 2

Use x86-64 Linux with GCC, GNU make, OpenMP and the standard checksum utilities. The optimized CPU path requires AVX-512 VNNI and VPOPCNTDQ. The build defaults to `ARCH=native`. Set `THREADS` and `TRIALS` to adjust the defaults of 24 and 8.

- `make run-cpu` builds just the CPU program, proves both batches and calls the standalone verifier.
- `make run-vk` requires Vulkan 1.4 headers, the loader development package, a matching driver, `glslc` and `spirv-val`. It compiles and validates eight shader variants. For the GPU matrix schedule on a host without the optimized CPU features, use `make run-vk ARCH=x86-64-v3` on a compatible CPU.
- `make compare` rotates CPU, Vulkan and two hybrid schedules in the same process. It compares proof bytes and intermediate projections and folds. The split schedule overlaps GPU commitment with CPU Gram.
- `make npu` uses the GPU commitment, the XDNA 2 Gram product and CPU projection and folding. Start in a Python environment with `fastflow-sdk==0.1.0`, NumPy 2, LLVM objcopy, the AMD XDNA driver and HRX device access. It uses all eight array columns and 16,384-bit panels. The first invocation compiles an image. A local socket pair carries the packed input and the 256 × 256 integer result. The benchmark used three warm trials with eight host threads.

The runners check [reference hashes](../wire.sha256) and remove the proof they generated. Use a directory free of previous proofs. For a retained SHA receipt, run `make cpu && ./cone-cpu cpu sha 1 && ./cone-cpu verify sha 1`. Rebuild in a clean directory after changing target architecture.
