# TinyASR Iris: 1.47× Two-Thread CPU Throughput for Vietnamese TinyASR on Intel Iris Xe

**Same laptop. Same TinyASR model. 31.8% less batch recognition time (17.24× vs 11.75× real time) on the tested Intel Iris Xe system.**

**Uncle Dao | Technical evaluation | 31 December 2026**  
**Independent evaluation of a Rust/Vulkan backend using the original TinyASR model weights.**

**Model credit:** [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) and upstream maintainer [dkaraush](https://github.com/dkaraush/tinyasr) created the speech recognition model and original engine. Uncle Dao's contribution is the Intel Iris Xe inference backend and evaluation, with original weights unchanged.

## Abstract

TinyASR Iris unlocks integrated Intel Iris Xe graphics for the existing Vietnamese TinyASR Zapformer model using a lightweight, native Rust/Vulkan backend, without a discrete GPU, cloud inference, or changes to model weights. On an Intel Core i5-1135G7 running Windows 11, we evaluated the original two-thread CPU recognition path against TinyASR Iris over the complete Vietnamese FLEURS test split: 857 recordings, 10,813.68 seconds of audio. Both configurations successfully recognized every recording. TinyASR Iris reduced measured PCM-to-final-transcript time from 920.05 to 627.38 seconds (**31.8% less time, 1.47× the throughput**), increasing processing speed from 11.75× to 17.24× real time. Encoder processing time fell by 41.3%. Corpus WER differed by 0.0346 percentage points, and CER by 0.0279 points in favor of CPU. The acceleration has a trade-off: peak process working set increased from 128.3 to 244.3 MiB. These measurements characterize one tested device and recorded-audio workload, not every device or live dictation experience.

## Why Intel Iris Xe?

GPU inference deployments often target NVIDIA CUDA or AMD ROCm. For example, [CTranslate2's GPU support](https://opennmt.net/CTranslate2/hardware_support.html) documents CUDA, ROCm and Apple MPS rather than an Intel Xe GPU backend. Intel GPUs are not unsupported in general: [OpenVINO explicitly supports integrated and discrete Intel graphics](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/gpu-device.html). Our focus is a narrower, practical gap: a native Rust/Vulkan backend for TinyASR's existing Vietnamese Zapformer model on the Iris Xe integrated GPU already present in a laptop, without requiring a discrete NVIDIA or AMD GPU. We do not claim to be the first Intel GPU ASR optimization or to outperform other Intel inference frameworks, which were not benchmarked.

## 1. What we built

The Vietnamese TinyASR runtime model is unchanged. The backend runs the convolutional front end, all four Zapformer encoder stacks, projection and output normalization on Vulkan. The CPU continues to handle feature extraction, voice activity detection, endpoint decisions and text decoding. Intermediate activations remain on the device until the encoder returns its output.

To limit the memory overhead of the GPU implementation, engineering features include build-time SPIR-V generation, an optional compatibility-checked local Vulkan pipeline cache, a bounded 128 MiB storage buffer (48 MiB scratch, 80 MiB resident parameter capacity), exact INT4 packing for representable grouped weights with lossless INT8 fallback, time-tiled scratch reuse, and guarded mapped memory and command submission. On the tested model, 159 matrices were packed without needing grouped INT8 fallback. This is an inference-time representation change, not model training, fine-tuning or a new checkpoint. The 128 MiB allocation is not the same as the measured 244.3 MiB process working set.

## 2. Evaluation method

- **Hardware:** Intel Core i5-1135G7 (4 physical cores, 8 logical processors), integrated Iris Xe, driver 32.0.101.7092; 16 GiB-class system RAM (16,513,824 KiB visible to Windows), Windows 11 x64. Rust/Cargo 1.96.0, ash 0.38.0, Naga 27.0.3, Vulkan 1.3. External power was connected at both controller starts.
- **Data:** [Google FLEURS, Vietnamese test split](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/vi_vn), revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`. All 857 distinct recordings, 347 sentence identifiers, 173,018,880 mono IEEE float32 samples at 16 kHz, duration 4.98–38.10 seconds per clip. Recorded clips sharing a sentence ID were retained rather than deduplicated. Archive, TSV and extracted per-record sample hashes checked. No resampling or PCM quantization.
- **Baseline:** TinyASR's unchanged CPU encoder computation (pinned source), with a test-only instrumented hook forwarding to upstream `ZapEncoder::encode` and no Vulkan graph. Both configurations run on the same laptop/model/VAD, use the same prepared runtime, batch recognition/decoder and two host threads. Two threads were fixed by the experimental protocol, not claimed as the upstream default or fastest CPU setting. CPU 4/8 threads were not tested. A missing GPU graph is a hard error in Iris mode; every successful Iris recording had actual encoder calls and output frames.
- **Execution:** CPU and Iris were measured sequentially in a predeclared 12-block experiment with balanced run-order permutations. The blocks follow published TSV order, with boundaries floor(857 × b/12) to floor(857 × (b+1)/12) for b=0…11. CPU preceded Iris in blocks 0, 1, 2, 6, 7, 8; Iris preceded CPU in blocks 3, 4, 5, 9, 10, 11. Other engineering measurements were interleaved but are not a public comparator. Each configuration used 12 separate worker processes, no parallel recognition or builds. All completed results were retained with no duplicate recording keys. A resource guard paused the wider validation once; it resumed from the checkpoint using the same frozen hashes. OS/driver caches, load and temperature were not fully controlled. Both reported configurations achieved 857/857 success, no missing or empty results, and 12/12 worker exits 0.
- **Metrics:** PCM-to-final-text wall time excludes PCM file reading and startup; encoder timings include GPU submission/synchronization and result retrieval. RTF is total inference time divided by total audio seconds; throughput is reciprocal. Warm latency uses nearest-rank P50/P95 excluding the first actual encoder invocation's recording per process. Working set is Windows per-process resident memory, not total system memory or GPU VRAM. GPU engine samples are PID-filtered busiest-engine percentages, not power or device-wide utilization.
- **Accuracy:** the raw reference and every hypothesis were normalized identically using Unicode NFC, lowercase, replacing characters in Unicode general category P* with spaces, collapsing whitespace and preserving Vietnamese accents. WER is corpus-level edit distance on whitespace-delimited tokens (Vietnamese syllable-style, not segmented lexical words); CER uses code points excluding whitespace. Denominators: 26,021 tokens and 89,618 characters. All records counted.

## 3. Results

| Metric | TinyASR CPU (2 threads) | TinyASR Iris |
|---|---:|---:|
| Successful recordings | 857/857 | 857/857 |
| Errors / missing / empty | 0 / 0 / 0 | 0 / 0 / 0 |
| Audio duration (s) | 10,813.68 | 10,813.68 |
| Recognition time (s) | 920.053 | 627.384 |
| Real-time throughput (higher is better) | 11.75× | 17.24× |
| RTF (lower is better) | 0.08508 | 0.05802 |
| Encoder total (s) | 763.751 | 448.210 |
| Warm P50 (ms) | 946.9 | 646.4 |
| Warm P95 (ms) | 2,017.0 | 1,354.4 |
| Median launch-to-first nonempty text (ms) | 1,324.1 | 1,490.1 |
| Median model verification/load (ms) | 426.7 | 372.2 |
| Median Vulkan graph initialization (ms) | N/A | 94.1 |
| Peak process working set (MiB) | 128.3 | 244.3 |
| Median post-warm working set (MiB) | 56.8 | 202.6 |
| Measured per-file worker CPU time (s) | 1,461.8 | 254.4 |
| CPU use (% of one logical core; per-file interaction) | 158.6 | 40.4 |
| GPU busiest-engine P50/P95 (% of PID-attributable sample) | Not sampled | 67.2 / 81.5 |
| WER (edits / tokens) | 6.8906% (1,793/26,021) | 6.9252% (1,802/26,021) |
| CER (edits / characters) | 4.6687% (4,184/89,618) | 4.6966% (4,209/89,618) |

CPU-use denominator: sum of worker user+kernel CPU time deltas over each recording divided by sum of controller interaction wall times (includes request/response and PCM I/O, excludes pre-start/teardown); 921.453 s CPU and 629.315 s Iris. Per-file CPU seconds do not include process startup. First-use weight conversion/upload is included in encoder and recognition timing for first encoded recording; its Iris median was 593.5 ms (not a separate additive latency). GPU valid samples: 627/641 (~1 s intervals).

### Speed and accuracy

TinyASR Iris saved 292.67 seconds in aggregate, reducing time by 31.81% and increasing throughput by approximately 46.65%. Encoder time fell by 41.31%; warm median and 95th-percentile end-to-end latency fell by 31.73% and 32.85%. Iris was faster on 820 of 857 matched recordings. Measured per-file worker CPU time was about 82.6% lower. This indicates reduced CPU work, not measured improvements for other applications; CPU and integrated GPU share memory bandwidth, power and thermal budgets. Paired median recognition-time difference was 275.461 ms in favor of Iris; Iris was faster in 820/857 recordings and not faster in 37. Total-time reductions across 12 blocks ranged 25.97%–37.38% (median 31.61%). Non-encoder time (total recognition less encoder) was 156.30 s CPU versus 179.17 s Iris (+22.87 s); consequently the 41.3% encoder saving yields a 31.8% end-to-end saving. The cause of the non-encoder difference was not isolated.

The GPU output matched CPU raw transcripts on 794/857 recordings, and normalized transcripts on 812/857. The net difference was nine additional token edits and 25 additional character edits in the Iris arm. Both arms executed 1,770 encoder calls; five recordings had different aggregate frame counts. Different endpoint decisions are a possible explanation; the specific cause was not isolated across all five. Corpus-level accuracy was very close, but we do not claim bitwise CPU/GPU equivalence or an improvement in recognition accuracy.

The complete dataset includes 13 pre-freeze diagnostic recordings used during implementation selection. To avoid presenting it as an untouched holdout, we also computed the 844-record sensitivity analysis excluding these diagnostics. Both arms processed all 844: CPU WER 6.9109% (1,771/25,626) vs Iris 6.9500% (1,781/25,626); CPU CER 4.7001% (4,146/88,210) vs Iris 4.7319% (4,174/88,210). On the same 844 clips, 10,633.20 audio seconds, CPU took 902.900 s (11.78× real time) and Iris 617.620 s (17.22× real time), a 31.60% reduction. WER/CER deltas are +0.0390/+0.0317 percentage points; excluding selection records does not change the speed/accuracy interpretation. The 13 excluded public FLEURS recording filenames were: `10057024225045006889.wav`, `10072308967409148015.wav`, `10078277432407694754.wav`, `10093159547857080890.wav`, `1015279164912843543.wav`, `1015563747297542961.wav`, `10169179696365895477.wav`, `10185666587391780903.wav`, `10188670312101823236.wav`, `1020360004532126324.wav`, `11806133943011932690.wav`, `5879973784063013669.wav`, `6277662445731001268.wav`.

### Trade-offs

Iris used 116.0 MiB more peak process memory than CPU (about 90.4% higher); median post-warm working set increased from 56.8 to 202.6 MiB. Post-warm median working set was about 3.57× CPU's. Launch-to-first-finalized text was observed to be about 166 ms longer (12.5%); ranges were 830.5–2,005.2 ms CPU and 1,214.3–2,639.3 ms Iris (12 starts each). Model load times ranged 242.9–543.2 ms CPU and 246.3–794.2 ms Iris, so the median model-load difference is not attributed to the backend. Shared graphics allocations and driver memory may not be fully represented by process working set. GPU hardware preparation must therefore be amortized across repeated recognition. The CPU path remains a sensible fallback where memory is scarce, GPU is unsupported or cold-start latency matters. The GPU's explicit cache was created once and accepted as a seed in eleven subsequent launches; acceptance is not proof of a cache hit. Neither OS nor driver caches were flushed.

## 4. Validity and next steps

This is a single-device engineering evaluation. It does not measure live microphone capture, pause detection through UI, power draw, battery life or full system GPU memory. We did not test English, other TinyASR architectures, or Android. Load and driver/OS caches were uncontrolled, and the measured precision should not be confused with generalizable guarantees. Sampled median system CPU was 47.75% in CPU runs and 34.8% in Iris runs; minimum available physical memory was 1,020 and 1,186 MiB, respectively. The repeated sentence IDs (347 underlying prompts) also preclude treating all 857 as independent linguistic observations. A separate internal engineering record retains variant-selection experiments, numerical parity checks and all run logs; the public evaluation reports the original TinyASR CPU path and TinyASR Iris on the same hardware. Seven host tests and 21 device regression shapes were checked for the selected candidate. The report does not include the audio or transcripts.

The results support testing a GPU-backed local recognition mode in the intended desktop app, with the CPU path retained and a separate live/replay evaluation before any deployment. They do not establish production readiness or the quality of a new model.

## 5. Reproducibility and source identity

The runtime is based on [TinyASR commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84), and uses the original [TinyASR Vietnamese model](https://huggingface.co/TelegramMessenger/TinyASR) revision `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`. The same model and VAD artifacts were used in both arms. Reproducibility requires the pinned assets, release-mode Rust build with locked dependencies, equivalent batch decoder and endpoint behavior, and the recorded 12-block protocol. The library and each benchmark wrapper are separate Cargo packages; their build/lock file hashes differ because of the wrapper package and Naga placement (runtime in the earlier engineering reference, build-time in Iris). Parsed lock files have identical 36 external dependency entries, including versions, checksums and dependency lists. Both benchmark wrappers used the same release profile (Naga opt-level 1) and empty explicit rustflags in their recorded Cargo fingerprints. The exact official benchmark harness and run manifests are retained locally. A separate standalone Rust/Python reproduction example has now been prepared and built from a fresh copy of the pinned upstream; 7/7 library tests and six recordings under both CPU and Iris completed, matching all 12 official raw transcript hashes, encoder-call and output-frame counts. Pinned model/VAD and 857-record PCM preparation were independently verified. This is a limited integration check, not a second full-corpus benchmark. The [standalone reproduction guide](https://github.com/thanh-abaii/tinyasr-iris/blob/main/REPRODUCE.md) includes build and evaluation instructions.

| Artifact | SHA-256 |
|---|---|
| FLEURS test archive, 544,139,865 B | `b359261216ef14b8eea159abce794e270c2a0be903218cf1e1e8f7c7c1565b5c` |
| FLEURS test TSV | `eb744c2be5f677b49c35527d428a4f647294bd0f67abd790c296e91efaaffb93` |
| Vietnamese model archive, 36,794,068 B | `57435cb0ccc03aabd571b15fe550dcb5474f7abc75d4e7f541aaa7d5cf6d25fe` |
| Vietnamese model, uncompressed | `6c4f2ad58ad6444bae8c636c98d0ed6ef8305f266bac5769d948dcb366ade31f` |
| Silero VAD archive, 1,936,861 B, from same pinned TinyASR repository | `4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13` |
| Silero VAD, uncompressed | `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31` |
| CPU reference benchmark executable | `8a840539a28bce22fe3c1217469321340b4c210a02b7d3630191fbc29f18b101` |
| Iris benchmark executable | `aa4b48203b0edbcd4b52e73d4feecfca1e116dce0cd7e09dd6448502fb70bac2` |
| Iris WGSL | `b15972f0abfd46e4f1a0b1de044762df81c027743d21bb63b5bd69c7a02c1954` |
| Frozen run descriptor | `66a101db05b7547475ee262337b760407cd2caa6f973419d5212e0853c64ac18` |

All 71 protected baseline/application/model files and 43 frozen benchmark/dependency/binary files matched their pre-run SHA-256 and size. The upstream TinyASR code and quantized model are Apache-2.0; Silero VAD is MIT; FLEURS is CC BY 4.0. See the [TinyASR model card and license](https://huggingface.co/TelegramMessenger/TinyASR), [maintainer's clarification on the license change](https://github.com/dkaraush/tinyasr/issues/80), [Silero VAD](https://github.com/snakers4/silero-vad), [FLEURS data card](https://huggingface.co/datasets/google/fleurs) and [FLEURS paper](https://arxiv.org/abs/2205.12446). FLEURS attribution: Google, Conneau et al. (2022), *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech*, [arXiv:2205.12446](https://arxiv.org/abs/2205.12446), dataset under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Audio samples were losslessly extracted; reference and hypothesis text were normalized as specified above. Neither audio nor transcripts are distributed here.

TinyASR Iris is an independent research and engineering project by Uncle Dao. No affiliation with Telegram, Intel or the TinyASR authors is implied. The [backend source](https://github.com/thanh-abaii/tinyasr-iris) is distributed under Apache-2.0. The original model weights are unchanged.

**Conclusion:** on this system, TinyASR Iris delivered 1.47× the recognition throughput of the original two-thread CPU path over the complete Vietnamese FLEURS test split, with nearly the same corpus WER/CER and explicitly higher process memory. That is the measured benefit and trade-off.
