<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# AMD/HIP/ROCm port architecture and implementation plan

Status: proposed for design review  
Integration branch: `user/colivier/DeepStream-amd`  
Initial validation target: Linux x86_64, ROCm/HIP, AMD Radeon RX 9060 XT (`gfx1200`)

## 1. Objective and parity contract

Add AMD/HIP/ROCm as a first-class DeepStream GPU backend while preserving the
existing CUDA backend. A user must be able to select AMD explicitly, build from
a clean checkout, install into an isolated root, and run the DeepStream sample
and reference workloads with AMD implementations of the GPU operations.

The portability boundary is the existing DeepStream public surface where that
surface is vendor-neutral in behavior:

- GStreamer element names, pad capabilities, events, properties, and metadata.
- Existing application configuration keys and YAML graphs, with backend-specific
  additions only where no portable interpretation exists.
- Public C/C++ metadata, buffer, inference, custom parser, and Service Maker APIs.
- Sample applications, model preparation, packaging, containers, and Python APIs.

A single build selects one GPU backend. AMD and NVIDIA installations can coexist
at different roots, but an AMD process must never load NVIDIA GPU runtime
libraries or interpret a CUDA pointer, TensorRT engine, or NVIDIA-only binary
plugin as an AMD object. Source compatibility is required for portable custom
plugins; binary compatibility is required within each backend, not between CUDA
and HIP binaries.

Parity is functional and behavioral. Numerical comparisons use documented
per-operation tolerances because CUDA and ROCm kernels need not be bit-identical.
Performance and memory use are measured and reported for every end-to-end
reference workload, without assuming different GPUs have identical throughput.

### Completion rule

Parity is reached only when the machine-readable component ledger introduced in
PR1 has an AMD implementation and passing validation for every portable build
and runtime component. A component cannot be marked complete because it compiled,
loaded, or was skipped. Each ledger entry records:

- source target, installed artifact, public element/API, and CUDA dependencies;
- AMD implementation and replacement ROCm/system dependencies;
- unit, integration, and end-to-end tests;
- supported formats, data types, batch modes, and multi-GPU behavior;
- known hardware-specific differences and their explicit runtime behavior;
- validation host, GPU, ROCm version, commit, and test evidence.

NVIDIA-exclusive hardware capabilities such as DLA, Jetson NvSci/NVRM, NVLink,
and encrypted TensorRT engine formats are classified individually. Where an AMD
feature can provide the same behavior, the portable API gains an AMD equivalent.
A vendor-specific capability with no meaningful AMD equivalent remains an
NVIDIA-only ledger entry and must fail explicitly if requested in an AMD build.
Unimplemented or untested portable entries prevent a full-parity declaration.

## 2. Current constraints confirmed by inspection

- `build/build.sh` requires `nvcc`, selects only CUDA versions, downloads NVIDIA
  proprietary runtime assets, and installs into `/opt/nvidia/deepstream`.
- Component Makefiles independently require `CUDA_VER` and hardcode CUDA include
  paths, libraries, and compiler invocations.
- `src/utils/nvdsinfer/nvdsinfer_backend.h` combines the abstract execution
  interface with CUDA types; `nvdsinfer_model_builder.h` exposes TensorRT network
  and engine types through model construction.
- `NvBufSurface` and `NvBufSurfTransform` are central public ABIs, but their
  implementations are supplied as NVIDIA binaries rather than built from this
  source tree.
- Twenty-nine `.cu` files implement inference conversion, preprocessing,
  tracking, OSD, dewarping, 3D, visualization, and test-source kernels. Hundreds
  of C/C++ translation units also include CUDA, NvBufSurface, TensorRT, VPI, NPP,
  or related headers.
- Vendor-neutral metadata, messaging, REST, analytics, configuration, and Service
  Maker code is interleaved with GPU-specific code and must remain shared.
- `deepstream_libraries` separately depends on CVCUDA, NvImageCodec,
  PyNvVideoCodec, CUDA PyTorch, and related NVIDIA Python packages.

The initial validation host already exposes the required AMD building blocks:
HIP/ROCm, MIGraphX, RPP, rocJPEG, VA-API headers, and GStreamer VA-API elements.
The installed MIGraphX API supports asynchronous execution on a caller-provided
HIP stream. HIP exposes DMA-BUF capability and virtual-memory shareable-handle
APIs. These capabilities still require runtime interoperability tests before
zero-copy support is declared.

## 3. Architecture decisions

| Area | Decision |
|---|---|
| Build selection | `GPU_VENDOR=nvidia` remains the default; `GPU_VENDOR=amd` selects ROCm. `ROCM_PATH` and `AMDGPU_TARGETS` override discovery. `CUDA_VER` is required only for CUDA builds. |
| Architecture vs. vendor | Keep `PLATFORM=x86|aarch64|sbsa` independent of `GPU_VENDOR`; AMD support starts with `PLATFORM=x86`. |
| Shared build rules | Add one shared Make fragment and matching CMake package variables for compiler, include, library, definitions, GPU architecture, and install-root selection. Component files consume these rather than defining their own CUDA policy. |
| Public compatibility | Preserve vendor-neutral DeepStream APIs and element names. Add neutral aliases for GPU memory and stream concepts without renumbering existing public enums or changing public structure layouts. |
| Internal GPU API | Introduce explicit `DsGpu*` types/functions for device, stream, event, memory, copy, synchronization, and error handling. CUDA and HIP implementations are separate compilation units. Do not globally macro-replace CUDA identifiers. |
| Kernel migration | Port kernels deliberately to HIP and audit warp size, intrinsics, atomics, textures, cooperative groups, graphs, and math behavior. HIPify tools may assist migration, but generated output is reviewed and maintained as source. |
| Buffer ABI | Build AMD implementations of `libnvbufsurface` and `libnvbufsurftransform` with unchanged public structure layouts and function signatures. HIP pointers occupy the existing device-pointer fields; DMA-BUF descriptors use the existing descriptor path. |
| Inference | Refactor TensorRT behind an engine-neutral internal interface, then add MIGraphX. ONNX is the portable model source. TensorRT engines are accepted only by the TensorRT backend. |
| Image processing | Prefer RPP for supported batched image operations and HIP kernels for missing semantics. Replace NPP/CVCUDA/VPI calls through internal operation interfaces rather than scattering vendor conditionals through plugins. |
| Video codecs | Use VA-API for AMD hardware decode/encode and DMA-BUF surfaces, with rocJPEG for JPEG operations where its API matches the required behavior. Preserve DeepStream codec-element behavior through AMD adapter implementations. |
| Profiling | Map the existing optional NVTX helper to ROCtx on AMD, retaining the same call sites and no-op behavior when profiling is unavailable. |
| Installation | Centralize `DS_ROOT`, library, binary, include, and sample directories. Validation installs into isolated roots so AMD and NVIDIA runs cannot accidentally resolve each other's libraries. |
| Proprietary assets | AMD builds download only portable sample data and explicitly permitted third-party assets. They never install the NVIDIA proprietary runtime bundle. |

## 4. GPU runtime, buffers, and synchronization

### 4.1 Internal runtime

A new runtime library is built before `gst-utils` and contains:

- device enumeration, selection, properties, architecture, and peer access;
- stream and event ownership, priorities, wait/record, and timed synchronization;
- device, pinned-host, and managed allocation plus asynchronous copies;
- external-memory and DMA-BUF import/export, with ownership and lifetime rules;
- backend-qualified error messages and a process-wide active-backend identifier.

Existing `CudaStream`, `CudaEvent`, and `CudaBuffer` users migrate to neutral
internal names. CUDA typedefs can remain in the CUDA implementation to minimize
churn, but HIP types must not leak into public CUDA headers.

### 4.2 `NvBufSurface` behavior

The AMD implementation preserves allocation, mapping, copy, import, transform,
composite, and synchronization semantics. Neutral aliases such as GPU device,
GPU pinned, and GPU unified memory map to existing enum values; existing CUDA
names retain their values and meaning in CUDA builds. AMD configuration accepts
portable aliases and legacy DeepStream memory selections where their behavior is
unambiguous.

Every surface tracks its backend, device, planes, pitches, offsets, ownership,
external-memory handle, and outstanding synchronization privately. No public
reserved fields are repurposed. Cross-device and cross-backend operations are
validated rather than reinterpreted.

`NvBufSurfTransform` operations accept a HIP stream through the neutral session
API. Synchronous entry points wait exactly as their contracts require; async
entry points return a HIP-event-backed synchronization object. CPU mapping waits
for pending writes. Destruction waits or records safe ownership transfer so
in-flight work cannot outlive imported memory.

### 4.3 Zero-copy interoperability gate

Before codec and pipeline parity is claimed, a focused integration test must:

1. Decode an H.264 sample to a VA-API DMA-BUF on the AMD GPU.
2. Import the buffer into HIP, preserving plane layout and DRM format modifiers.
3. Run an RPP or HIP color conversion and a MIGraphX inference without a host copy.
4. Export the result to a VA-API encoder or an explicit DMA-BUF sink.
5. Verify frame contents, timestamps, fence/event ordering, and repeated cleanup.

If a particular VA-API layout cannot be imported, the adapter may use an
explicit GPU-to-GPU staging copy. That path is measured and visible in logs and
caps negotiation. A host-copy fallback must be explicit and must prevent the
zero-copy ledger entry from passing.

## 5. Inference engine

### 5.1 Engine-neutral refactor

Split the current inference implementation into:

- neutral model metadata, tensor shapes/data types, batch profiles, precision,
  allocator, stream/event, execution, and output-copy interfaces;
- TensorRT model parsing, engine building, plugins, and execution, compiled only
  for `GPU_VENDOR=nvidia`;
- MIGraphX ONNX parsing, compilation, shape handling, and asynchronous HIP
  execution, compiled only for `GPU_VENDOR=amd`.

The existing `NvDsInferContext` C API and output-parser callbacks remain stable.
TensorRT-specific public custom model-builder interfaces remain available to
CUDA custom plugins and produce a clear AMD diagnostic if a caller tries to use
them as AMD engines. Portable custom output parsers continue to work unchanged
when their tensor dependencies are portable.

### 5.2 MIGraphX behavior

- Load ONNX directly; optionally load a validated MIGraphX serialized program
  cache through `model-engine-file` with a distinct documented format.
- Key compiled-program caches by model digest, full input shapes, dynamic-shape
  profile, batch, precision, MIGraphX version, and GPU architecture.
- Support static and dynamic batches, FP32, FP16, INT8 calibration/quantization,
  input/output binding order, tensor metadata, and asynchronous output copies.
- Compile/cache each required dynamic shape explicitly and reject shapes outside
  the configured profile before execution.
- Keep execution on the requested HIP stream and pass external input/output
  buffers without implicit host staging.
- Report unsupported ONNX operators and engine-specific configuration precisely.
  CPU execution is never selected silently for an unsupported GPU model.

Model-preparation scripts gain an AMD path that produces or consumes ONNX and
MIGraphX artifacts. TAO/TLT and TensorRT-only models require a portable ONNX
export or a documented AMD model conversion produced from the same model
source. TensorRT plugin behavior is ported to a supported MIGraphX operator,
HIP pre/post-processing, or another AMD execution backend where required by the
ledger. Substituting a different model does not qualify as model parity.

An operator-coverage spike precedes broad plugin migration. If MIGraphX cannot
cover a required portable ONNX workload, the engine interface permits an ONNX
Runtime ROCm/MIGraphX execution provider as an additional AMD backend; selecting
it must preserve the same metadata and asynchronous buffer contracts.

## 6. Media, plugins, and GPU libraries

### 6.1 Codec adapters

AMD adapters preserve the DeepStream decode/encode element contracts while using
VA-API codec elements internally. They translate supported properties, caps,
DRM formats, timestamps, force-key-unit events, draining, errors, and dynamic
resolution changes. Unsupported NVIDIA properties are rejected with named
errors instead of ignored.

The implementation maps each codec/profile/level separately. The initial host
has VA-API H.264, H.265, VP9, AV1, and JPEG decode and H.264, H.265, and AV1
encode factories; availability is probed at runtime rather than assumed for all
AMD GPUs.

### 6.2 Image and stream operations

Implement AMD backends for the shared operations used by stream mux/demux,
video convert, tiler, blender, preprocessing, postprocessing, segmentation,
OSD, dewarping, video templates, and test sources:

- pitch/layout/color conversion and crop/resize/scale;
- letterboxing, normalization, mean subtraction, channel reorder, and batching;
- composition, alpha blending, rotation, mirroring, and warping;
- masks, boxes, text, oriented boxes, and segmentation visualization;
- GPU buffer pools, caps features, and GstMeta ownership across element boundaries.

RPP handles operations with equivalent tensor semantics. Focused HIP kernels
cover gaps and preserve plane alignment and batch indexing. hipBLAS/hipFFT and
other ROCm math libraries replace their CUDA counterparts only through explicit
build and API mappings.

### 6.3 Tracking, analytics, and specialized components

Port IOU/NvSORT/DeepSORT/NvDCF/ReID/Segmenter and related frame transforms while
keeping tracker configuration and metadata contracts. Replace VPI, NPP, CUFFT,
CUBLAS, and TensorRT dependencies with audited RPP/HIP/hipFFT/hipBLAS/MIGraphX
operations. Warp-size assumptions receive focused tests on AMD wave32 and any
additional supported target architectures.

Vendor-neutral messaging, serialization, REST, audio, analytics, and Service
Maker code continues to compile shared. Their GPU-facing buffer and tensor
adapters are ported and tested independently. DS3D, optical flow, vision
encoder, Sparse4D, custom TAO parsers, and Python text/vision components each
receive a ledger entry and AMD implementation or an explicit hardware-specific
classification; none disappears silently from the AMD build summary.

## 7. Python, applications, packaging, and containers

- Build `pyservicemaker` against the selected backend and run its existing test
  suite plus AMD buffer/tensor interoperability tests.
- Add an AMD execution path for `deepstream_libraries`: HIP-aware tensors, RPP
  image operations, rocJPEG/VA-API media, and MIGraphX or ROCm PyTorch inference.
  Preserve public batching, layout, synchronization, and pipeline behavior.
- Add ROCm backend templates and schema/docs/tests to Inference Builder when its
  generated pipelines select inference or GPU media operations.
- Update sample/reference/TAO applications and their configs to select portable
  AMD elements and models automatically while retaining explicit overrides.
- Split NVIDIA runtime assets from portable sample data. Add ROCm dependency
  checks, AMD package metadata, install/uninstall logic, and an AMD Docker build
  with `/dev/dri` and `/dev/kfd` device setup.
- Produce separate CUDA and ROCm packages and record backend, ROCm version, GPU
  architecture, and dependency versions in package manifests and diagnostics.
- Update `AGENTS.md`, build guides, component READMEs, skills, and example prompts
  whenever behavior or workflow changes.

## 8. Worktree and PR sequence

Every row is implemented in its own worktree and branch based on the latest
integration branch. Large rows are split into smaller PRs without combining
unrelated major tasks. Each PR updates the parity ledger and relevant docs.

| PR | Major task | Required exit evidence |
|---|---|---|
| 0 | This architecture and parity plan | Two independent design reviews reach no findings. |
| 1 | Backend selection, shared build rules, isolated install roots, dependency probes, component ledger | Clean CUDA configure/build remains valid; AMD configure rejects missing dependencies accurately; ledger covers every installed artifact. |
| 2 | GPU runtime, `NvBufSurface`, transforms, external memory, buffer pools | CUDA/HIP unit tests, async/lifetime tests, DMA-BUF/HIP interoperability test, no NVIDIA ELF dependencies in AMD runtime. |
| 3 | VA-API decode/encode and codec adapters | Codec/property/caps tests, timestamp and dynamic-source tests, zero-copy decode-to-transform evidence. |
| 4 | Core image/stream operations, mux/demux, convert, tiler, blender | Per-format golden-image tests, batching/caps/metadata tests, multi-stream stress tests. |
| 5 | Engine-neutral inference refactor and MIGraphX backend | TensorRT regression tests; ONNX static/dynamic batch, FP32/FP16/INT8, async and custom-parser tests; single-stream inference pipeline. |
| 6 | HIP image kernels, pre/postprocess, OSD, segmentation, dewarp, templates | Kernel parity suites and end-to-end visual/tensor comparisons. |
| 7 | Trackers, ReID, analytics, model mux, inference evaluation | Tracker accuracy/metadata tests, ROCm math coverage, multi-stream tracking pipeline. |
| 8 | Source4 and primary sample/reference/TAO application parity | Four-stream decode/inference/tracker/secondary-inference/tiled-output sanity test with newly installed AMD binaries. |
| 9 | Service Maker and `pyservicemaker` | Existing C++/Python tests and YAML graph parity on AMD. |
| 10 | Remaining specialized video, DS3D, optical-flow, vision, and custom-model components | Component-specific AMD tests and complete ledger disposition. |
| 11 | `deepstream_libraries` and Inference Builder | Python unit/integration tests and representative decode/resize/classify/detect/segment/transcode runs. |
| 12 | Packaging, Docker, install/uninstall, diagnostics, final documentation | Clean isolated AMD package install and container run; CUDA package regression; final ledger and parity audit. |

Dependencies are sequential where a PR consumes earlier runtime interfaces.
Independent work may proceed in parallel worktrees, but each is rebased and
revalidated immediately before merge.

## 9. Review protocol for every major task

1. Run focused local validation and inspect the complete diff.
2. Open a PR targeting `user/colivier/DeepStream-amd` with test evidence and
   updated ledger entries.
3. Request a read-only review from two independent agents, each at its maximum
   reasoning setting. One reviews architecture/API/concurrency and the other
   reviews correctness/build/test coverage; both may inspect the whole diff.
4. Classify every finding, reproduce it where applicable, and fix all valid
   correctness, compatibility, lifecycle, security, and test gaps. Record any
   disputed finding with concrete evidence rather than dismissing it.
5. Repeat the complete review with both agents after each change round. Merge
   only when both return no findings and the required validation passes on the
   final commit.
6. Merge the PR into the integration branch, fast-forward subsequent worktrees
   onto it, and remove the merged worktree. Keep review evidence in the PR.

Design review follows the same no-findings gate before PR1 implementation begins.

## 10. Validation strategy

### Per-change validation

- Build affected CUDA and AMD targets from clean worktrees.
- Run existing tests plus focused unit/golden/integration tests.
- Inspect AMD ELF dependencies and runtime loader paths for accidental CUDA,
  TensorRT, NVIDIA VPI, or `/opt/nvidia` leakage.
- Verify unsupported options fail explicitly and no GPU operation silently falls
  back to host execution.
- Exercise allocation/copy/map/transform/inference destruction under active
  asynchronous work and repeated pipeline construction/teardown.

### Full AMD acceptance pass

Run from a clean checkout and isolated install root:

```bash
GPU_VENDOR=amd ROCM_PATH=/path/to/rocm DS_ROOT=/path/to/amd-root \
  bash build/build.sh --package
```

Then run the complete ledger, including:

- source4 with four active sources and validated inference/tracker metadata;
- single- and multi-stream dynamic-source, mux/demux, tiler, OSD, encode/decode;
- detector, classifier, segmentation, instance-mask, and custom tensor parser;
- primary/secondary inference, tracking/ReID, analytics, messaging, and REST;
- Service Maker C++/Python and YAML graph applications;
- supported specialized and `deepstream_libraries` workflows;
- multi-GPU/P2P tests on a multi-GPU AMD host before that ledger entry passes;
- prolonged stress, repeated start/stop, leak checks, and GPU error injection.

Run the repository's standard NVIDIA build/package and source4 sanity test on an
NVIDIA host after shared-code changes. A result is marked unverified when the
required hardware or external SDK is unavailable; it is never counted as passed.

### Final parity audit

The final PR includes generated ledger summaries, exact commands and versions,
build/package logs, runtime results, known hardware-specific differences, and a
scan proving that every AMD-installed target has a reviewed source implementation
and valid runtime dependencies. Any unresolved portable entry keeps the overall
port incomplete and visible in the final status.
