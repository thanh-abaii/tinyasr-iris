# Reproduce TinyASR Iris on Windows / Intel Iris Xe

**Model credit:** [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) and its upstream maintainer [dkaraush](https://github.com/dkaraush/tinyasr). This project is an independent Rust/Vulkan inference backend for the unchanged Vietnamese TinyASR model, by Dao Trung Thanh (Uncle Dao); it does not train or publish a new checkpoint. Code in this reproduction package is Apache-2.0; TinyASR upstream Apache-2.0, Silero VAD MIT, FLEURS CC BY 4.0. No audio, model weights, transcripts, binaries, internal application source or credentials are included.

## Requirements and build
Windows 11 x64, compatible Intel Iris Xe Vulkan 1.3 driver supporting integer dot products; Rust/Cargo 1.96.0 tested, Git, PowerShell 7, Python 3.12.9 with psutil 7.0.0. Use a virtual environment if you need to install the pinned Python dependency; installations are the operator's decision. Allow sufficient disk space for 544 MB compressed FLEURS and ~692 MB float32 PCM plus Rust build cache and model files. No microphone needed.

From a fresh copy of this **standalone reproduction package**:
```powershell
git clone --filter=blob:none --no-checkout https://github.com/dkaraush/tinyasr.git .lab/upstream
git -C .lab/upstream sparse-checkout init --cone
git -C .lab/upstream sparse-checkout set src
git -C .lab/upstream checkout --detach c2e03f26442ab2e4b9e14c3919a85eede2f86d84
pwsh -NoProfile -File ./prepare.ps1 -Upstream .lab/upstream
$env:CARGO_TARGET_DIR = "$PWD/.lab/target"
cargo build --release --locked -j 1 --bin iris-repro
cargo test --release --locked -j 1 --lib
```
The preparation script refuses to overwrite an existing source copy. If build dependencies are already cached, add `--offline` to cargo commands. The GPU and encoder source are byte-identical to the measured candidate B; the standalone runner is independently implemented using TinyASR's published batch API and the fixed measurement protocol. Fresh local preparation matched 18/20 upstream Rust files byte-for-byte with the official prepared runtime, and the two differences were comment text only (no code change). Both use the same pinned dependency entries. GPU mode fails closed; CPU mode invokes TinyASR's upstream CPU encoder through instrumentation, with no Vulkan graph.

## Prepare pinned public data
```powershell
python tools/prepare.py
```
Downloads the unchanged VI and Silero weights from the pinned TelegramMessenger/TinyASR repository and Google FLEURS Vietnamese test TSV/archive from the pinned revision. The script checks SHA-256 and sizes, and extracts exactly 857 float32 mono 16 kHz recordings (no conversion), without extracting archive member paths. It creates a per-record PCM hash manifest and refuses inconsistent existing items. For fully pre-staged verified public assets:
```powershell
python tools/prepare.py --verify-only --data .lab/fleurs --models .lab/models
```
You may supply equivalent explicit local public asset directories; verify first. Never overwrite a failed or partial download automatically. Dataset: [FLEURS](https://huggingface.co/datasets/google/fleurs), Conneau et al., 2022 [arXiv:2205.12446](https://arxiv.org/abs/2205.12446), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Audio is copied losslessly as float32 PCM; reference/hypothesis scoring normalization is Unicode NFC, lowercase, replace P* punctuation by spaces, collapse whitespace, keep Vietnamese diacritics. CER removes spaces. No audio or text is distributed.

## Run
Run only one benchmark at a time. The controller uses BelowNormal workers, pauses on low available RAM and checkpoints every completed recording. The short check selects three fixed duration extremes/median from the public test split plus the first three non-selection IDs in source order:
```powershell
python -u tools/run.py --smoke --run .lab/repro-smoke
python -u tools/run.py --run .lab/repro-full
```
The full run evaluates 857 CPU + 857 Iris. Both use two host threads, TinyASR default beam, 640-sample pushes in full-context batch mode. For each of twelve contiguous blocks, the relative CPU/Iris order is the same as the official experiment, but the third internal engineering control is not run. Thus timing is a new measurement subject to system load, startup and hardware differences. Do not represent six-clip smoke as corpus reproduction. The program emits startup, latency, process CPU and working set measurements plus corpus WER/CER and exact hash equality. Only text SHA-256, normalized SHA-256, edit counts and timing are saved; no recorded transcript text. Optional cache uses an operator-owned directory under the run's .lab folder. This minimal harness does not reproduce PDH GPU-engine sampling; that supplementary counter is reported only for the original experiment.

To resume a paused run, verify no live controller or worker, available RAM at least 1.5 GiB, and reissue the exact same command/run directory. Compare the complete expected keys and events, including any failed attempts/worker exit codes, before reporting. New output IDs work in separate directories, never pick the best run retroactively.

## Scope
Public-facing report uses original TinyASR CPU (2 threads) and Iris Xe on the same laptop. This package is a reproducibility example, not a new model and not a production API/desktop app. No Windows settings changes, no discrete GPU needed on the tested system. Other Intel GPUs, English, live microphone or streaming and battery energy not tested. CUDA/ROCm are widely used execution backends; Intel has its own OpenVINO ecosystem. TinyASR Iris focuses on the specific Vietnamese Zapformer path on Intel Iris Xe. No claim of first-in-class or direct competitor benchmarking.

The report and aggregate data describe the frozen official evaluation. **Local clean-build verification, 31 Dec 2026:** fresh prepared source built in 3m55s with locked dependencies, 7/7 unit tests, and pinned model/VAD plus all 857 archive/PCM records verified. The independent driver processed six selected clips (82.08 s) under each backend, 12/12 successful and 12/12 exact raw text hashes, encoder call counts and frame counts matched the official per-configuration outputs. An initial low-memory guard stopped before any record was attempted; the same smoke run resumed when available. This is a strong small-sample integration check, not an independent full-corpus benchmark. No new performance headline is drawn from the smoke. Keep local data, weights, logs, caches and build outputs out of version control.
