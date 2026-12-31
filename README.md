# TinyASR Iris

[Vietnamese model on Hugging Face](https://huggingface.co/dtthanh/tinyasr-iris) · [Benchmark report](benchmark-public-en-20261231.md) · [Reproduction guide](REPRODUCE.md)

TinyASR Iris is an experimental Rust/Vulkan inference backend for the original Vietnamese [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) model on Intel Iris Xe running Windows 11 x64. Full credit for the model and original speech recognition engine goes to TelegramMessenger/TinyASR and upstream maintainer [dkaraush](https://github.com/dkaraush/tinyasr). Uncle Dao's contribution is the independent backend and evaluation, not model training or new weights.

The project explores two questions. How much startup work can move to build time? How little memory can the encoder use while preserving transcription quality?

## Status

The library is a work in progress. Cargo compiles WGSL to embedded SPIR-V. Vulkan device and pipeline creation still happen at runtime. This candidate uses a 128 MiB host-visible storage buffer (48 MiB reusable scratch plus 80 MiB resident tensors), with bounded scratch reuse and resident parameters. Grouped weights are stored in packed INT4 form only when the original signed codes are exactly representable; otherwise the original grouped INT8 path is used. Allocation size is not measured process RAM. The pipeline cache is opt-in: set `TINYASR_IRIS_CACHE_DIR` to an existing, private absolute directory on a local Windows drive containing a `.lab` path component (e.g. an operator-created `.lab/cache` directory). Other paths may be rejected; leave unset for no explicit cache. Incompatible or corrupt cache entries are not overwritten; cache acceptance does not establish a driver cache hit. Leave it unset to disable explicit on-disk caching.

The candidate's encoder source was evaluated through a separate Rust benchmark wrapper on all 857 recordings of the Vietnamese FLEURS test split (10,813.68 s) on a single Intel i5-1135G7/Iris Xe Windows laptop. Compared with the pinned TinyASR two-thread CPU encoder on the same machine/model, measured recognition time was 627.384 vs 920.053 s (31.8% less, 1.47× throughput); WER 6.9252% vs 6.8906%, CER 4.6966% vs 4.6687%, peak process working set 244.3 vs 128.3 MiB. Both completed 857/857. The standalone public API passed a 21-shape device regression; 7/7 library unit tests passed. These results apply to recorded audio on one laptop. Live dictation and production workloads remain untested. The [public benchmark report](benchmark-public-en-20261231.md), [aggregate metrics](benchmark-public-aggregate-20261231.json), and [standalone reproduction package](REPRODUCE.md) are included in this repository. A clean build and small-sample reproduction matched 12/12 official output hashes and frames; no second full-corpus run was claimed. No release binaries.

## What runs on the GPU

The Vietnamese `vi.tzf` model uses [Zapformer](https://github.com/dkaraush/tinyasr/blob/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/src/zapformer.rs). The backend runs the convolutional front end, all four encoder stacks and the final normalization on the GPU. Intermediate activations stay on the device until the encoder returns its output.

The host supplies 80-channel filterbank features and receives 512-channel encoder frames. Audio capture, feature extraction, speech detection and text decoding belong to the host application. This repository includes the encoder backend, build tools and a standalone benchmark runner.

## Build the library

Use Rust with edition 2024 support (tested rustc/Cargo 1.96.0), Git and PowerShell 7 on Windows 11 x64. Running the backend requires an Intel Iris Xe driver with Vulkan 1.3, integer dot products and host-visible, coherent, cached memory.

From the repository root, prepare a clean local checkout of the pinned TinyASR revision and build the library.

```powershell
git clone --filter=blob:none --no-checkout https://github.com/dkaraush/tinyasr.git .lab/upstream
git -C .lab/upstream sparse-checkout init --cone
git -C .lab/upstream sparse-checkout set src
git -C .lab/upstream checkout --detach c2e03f26442ab2e4b9e14c3919a85eede2f86d84
pwsh -NoProfile -File ./prepare.ps1 -Upstream .lab/upstream
cargo build --release --locked --lib
```

The preparation script creates a separate source copy in `.lab/tinyasr` and adds accessors for the encoder tensors. Run it once per fresh workspace. It refuses to overwrite an existing copy. Cargo builds the shaders with Naga and embeds SPIR-V in the library.

## Integration limits

Use one `IrisEncoder` per immutable model and language embedding. The current API accepts complete segments of 9 to 2,607 input frames. It assumes the tensor shapes of the Vietnamese model and uses a single-threaded, non-Send/non-Sync instance. It can panic on unsupported devices (including a device name not containing `Iris`), dimensions, nonfinite inputs, allocation or GPU execution failures. The library requires Windows and logs device/init/cache diagnostics to stderr. Streaming, recoverable error APIs and automatic CPU fallback are outside the current scope. After an uncertain GPU submission or fence failure, the affected instance may not be safely reused; do not rely on catch-and-retry.

## Evaluation and reproducibility

The evaluation used all 857 recordings in the [Google FLEURS Vietnamese test split](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/vi_vn), measured startup, time to first finalized transcript, warm inference latency, process working set and corpus WER/CER. Both configurations use the same TinyASR model and decoder; the CPU path calls the unchanged upstream CPU encoder via the instrumentation hook, not a separately packaged upstream binary. The separate benchmark wrappers and this library are different Cargo packages with identical 36 external lock entries (versions, checksums, dependency lists); the wrapper manifests/locks are individually frozen. The full report includes workload limitations and an 844-record sensitivity check excluding 13 pre-freeze diagnostics. Follow [REPRODUCE.md](REPRODUCE.md) to prepare the pinned assets, build the standalone runner and compare CPU and GPU results. The runner was checked on six recordings per configuration. The original evaluation harness, private application code and recordings are excluded.

## Upstream and attribution

The encoder implementation follows TinyASR at the revision pinned above. See the [upstream Apache-2.0 license](LICENSE-TinyASR), [attribution](NOTICE), [original license](https://github.com/dkaraush/tinyasr/blob/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/LICENSE), and the [Telegram TinyASR model card](https://huggingface.co/TelegramMessenger/TinyASR). The original TinyASR material is Apache-2.0; independent contributions by Dao Trung Thanh (Uncle Dao) are also licensed under [Apache-2.0](LICENSE). Model weights, recordings, benchmark transcripts, cache data and application code are excluded from this repository.

This is an independent experiment with no affiliation with Intel, Telegram or the TinyASR authors.
