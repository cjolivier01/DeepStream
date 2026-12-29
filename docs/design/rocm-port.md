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
and runtime component. The baseline is generated from tracked targets, optional
and separately built components, tools, initialized submodules, NVIDIA release
artifact contents, exported symbols, dynamically loaded libraries, GStreamer
factories, documented public APIs, samples, and optional workflows. A
bidirectional audit reconciles that baseline with both the AMD and CUDA
install/package manifests; an unbuilt or uninstalled component still requires an
entry. A component cannot be marked complete because it compiled, loaded, or was
skipped. Each ledger entry records:

- source target, installed artifact, public element/API, and CUDA dependencies;
- AMD implementation and replacement ROCm/system dependencies;
- unit, integration, and end-to-end tests;
- supported formats, data types, batch modes, and multi-GPU behavior;
- known hardware-specific differences and their explicit runtime behavior;
- validation host, GPU, ROCm version, commit, and test evidence.

A component is NVIDIA-only only when its defining behavior requires NVIDIA
hardware, an NVIDIA driver interface, or an NVIDIA binary format and no public
AMD implementation can preserve that behavior. Missing source, missing engine
support, proprietary NVIDIA implementations, and implementation effort do not
justify that classification. The initial allowed list is DLA execution, Jetson
NVRM/NvSci objects, NVLink topology/control, Rivermax-specific NIC control, and
CUDA/TensorRT binary engine/plugin ABIs. Portable multi-GPU/P2P, codec,
inference, tracking, and buffer behavior remains in scope even when the NVIDIA
implementation is closed. Reviewers must approve every NVIDIA-only ledger entry
against these criteria; AMD equivalents such as ROCm P2P are separate portable
entries.

NVIDIA-only entries fail explicitly if requested in an AMD build. Unimplemented
or untested portable entries prevent a full-parity declaration.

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
- Thirty-two tracked `.cu` files implement inference conversion, preprocessing,
  tracking, OSD, dewarping, 3D, visualization, test-source, SAM2, and YOLO
  kernels: 30 under `src/` and two under `tools/`. Hundreds of C/C++ translation
  units also include CUDA, NvBufSurface, TensorRT, VPI, NPP, or related headers.
- The proprietary dependency closure extends beyond the two surface libraries:
  `libnvdsbufferpool`, `libgstnvdsseimeta`, `libnvdsgst_audio`,
  `libnvds_audiotransform`, `libnvds_nmos`, optical-flow, and other binary
  artifacts have consumers or dynamically loaded entry points. The similarly
  named source-built `libnvdsgst_bufferpool` exports a different API and is not a
  replacement for binary `libnvdsbufferpool`.
- `libnvds_stats` exposes and links NVML, `nvdsinferserver` has separate CUDA IPC
  and Triton dependencies, Python tensor bindings hardcode CUDA DLPack devices,
  and install/package scripts assume NVIDIA paths and assets.
- Vendor-neutral metadata, messaging, REST, analytics, configuration, and Service
  Maker code is interleaved with GPU-specific code and must remain shared.
- `deepstream_libraries` separately depends on CVCUDA, NvImageCodec,
  PyNvVideoCodec, CUDA PyTorch, and related NVIDIA Python packages.

The selected initial ROCm tree is `$HOME/.local/rocm` (HIP 7.19.26503 and
MIGraphX 2.21.0), distinct from the older `/opt/rocm-6.4.1` tree also present on
the host. It exposes HIP, MIGraphX, RPP, rocJPEG, VA-API headers, and GStreamer
VA-API elements. The selected MIGraphX API has an asynchronous execution API;
its queue and event semantics must be pinned and probed rather than generalized
across ROCm releases. HIP exposes DMA-BUF-related capabilities, with support
varying by allocation API and ROCm version.

PR0A records a machine-readable capability manifest containing ROCm, MIGraphX,
Mesa, libva, GStreamer, kernel/amdgpu, and GPU versions, relevant header/library
paths, and the exact `hipcc`, `rocminfo`, `amd-smi`, `vainfo`, `gst-inspect`,
package-query, and kernel-version probe commands. Dependency probes verify every
capability used by the design; a different ROCm installation receives its own
manifest and interoperability results.

## 3. Architecture decisions

| Area | Decision |
|---|---|
| Build selection | `GPU_VENDOR=nvidia` remains the default; `GPU_VENDOR=amd` selects ROCm. `ROCM_PATH` and `AMDGPU_TARGETS` override discovery. `CUDA_VER` is required only for CUDA builds. |
| Architecture vs. vendor | Keep `PLATFORM=x86|aarch64|sbsa` independent of `GPU_VENDOR`; AMD support starts with `PLATFORM=x86`. |
| Shared build rules | Add one shared Make fragment and matching CMake package variables for compiler, include, library, definitions, GPU architecture, and install-root selection. Component files consume these rather than defining their own CUDA policy. Object, stage-state, resume, and CMake paths include a fingerprint of backend, toolchain, GPU architecture, SDK version, compiler, and install root. |
| Public compatibility | Preserve vendor-neutral DeepStream APIs and element names. Add neutral aliases for GPU memory and stream concepts without renumbering existing public enums or changing public structure layouts. |
| Internal GPU API | Introduce explicit `DsGpu*` types/functions for device, stream, event, memory, copy, synchronization, and error handling. CUDA and HIP implementations are separate compilation units. Do not globally macro-replace CUDA identifiers. |
| Kernel migration | Port kernels deliberately to HIP and audit warp size, intrinsics, atomics, textures, cooperative groups, graphs, and math behavior. HIPify tools may assist migration, but generated output is reviewed and maintained as source. |
| Buffer ABI | Build AMD implementations of `libnvbufsurface`, `libnvbufsurftransform`, and the distinct binary buffer-pool APIs with unchanged legacy structure layouts and function signatures. Add a versioned external-surface descriptor for multi-object DMA-BUFs, modifiers, and fences; use the legacy single-FD path only for layouts it can represent. |
| Stream ABI | Preserve `NvBufSurfTransformConfigParams.cuda_stream` for CUDA callers and add a neutral GPU-stream session API. AMD implementation code uses HIP streams through that API; the legacy field is never presented as type-safe HIP storage. Apply the same policy to public preprocessing and custom interfaces that expose CUDA types. |
| Inference | Refactor TensorRT behind an engine-neutral internal interface, then add MIGraphX. ONNX is the portable model source. TensorRT engines are accepted only by the TensorRT backend. |
| Image processing | Use HIP kernels as the primary NV12/RGBA, pitched-plane, per-frame transform/convert/composite implementation. Use RPP only for proven contiguous NCHW/NHWC tensor-stage operations with supported channels/data types and no extra copy or hidden synchronization. Replace NPP/CVCUDA/VPI calls through internal operation interfaces. |
| Video codecs | Use VA-API for AMD hardware decode/encode and DMA-BUF surfaces, with rocJPEG for supported JPEG decode. Use a separately validated libjpeg-turbo path for JPEG encode because rocJPEG does not provide the required encoder. Preserve DeepStream codec-element behavior through AMD adapters. |
| Display | Provide an `nveglglessink`-compatible AMD adapter using supported GstGL/window-system sinks and explicit headless sinks. Define the NVMM-compatible allocation and decodebin/autoplug negotiation expected by existing applications. |
| Profiling and telemetry | Map the optional NVTX helper to ROCtx and NVML-backed statistics to AMD SMI, preserving public metric units and unavailable-value semantics without exposing NVML in portable AMD headers. |
| Installation | Centralize `DS_ROOT`, library, binary, include, and sample directories. Add a non-system staging mode that performs no alternatives, linker-cache, global-cache, or system-Python mutation. Backend-specific launchers control ELF, GStreamer, registry, and Python search paths. Every DeepStream DSO carries an ELF backend note and exported backend symbol checked at plugin initialization, buffer entry, and custom-library load. |
| Proprietary assets | AMD builds download only portable sample data and explicitly permitted third-party assets. They never install the NVIDIA proprietary runtime bundle. PR1 records an AMD replacement or justified vendor-specific disposition for every artifact and symbol before scheduling its consumers. |

## 4. GPU runtime, buffers, and synchronization

### 4.1 Internal runtime

A new runtime library is built before `gst-utils` and contains:

- device enumeration, selection, properties, architecture, and peer access;
- stream and event ownership, priorities, wait/record, timed synchronization,
  and host callbacks;
- device, pinned-host, managed, and stream-ordered allocation plus asynchronous
  copies;
- textures, arrays, OpenGL interop, IPC handles, and application-visible device
  properties, each isolated to a neutral interface or a backend-specific unit;
- VA/DRM-owned external-memory import and cached mapping, with ownership and
  lifetime rules;
- per-device managed-memory, XNACK/HMM, migration, coherence, residency, DMA-BUF,
  and peer-access capabilities, including PCI/render-node identity;
- backend-qualified error messages and a process-wide active-backend identifier.

Existing `CudaStream`, `CudaEvent`, and `CudaBuffer` users migrate to neutral
internal names. CUDA typedefs can remain in the CUDA implementation to minimize
churn, but HIP types must not leak into public CUDA headers. ROCm managed memory
is not assumed to be CUDA unified memory: on systems without HMM/XNACK it may be
pinned-host backed. Legacy unified-memory requests are accepted only after a
runtime capability probe establishes the required behavior, and their actual
residency and copy path are reported.

PR1 generates the complete used-CUDA-symbol inventory and assigns every family
to a neutral abstraction, a backend-specific implementation unit, or the reviewed
NVIDIA-only list. The shared build fragment lives where both repository and
installed `sources/` layouts resolve it; `build/package.sh` ships and tests that
layout in the same change instead of relying on literal Makefile path rewrites.

### 4.2 `NvBufSurface` behavior

The AMD implementation preserves allocation, mapping, copy, import, transform,
composite, and synchronization semantics. Neutral aliases such as GPU device,
GPU pinned, and GPU unified memory map to existing enum values; existing CUDA
names retain their values and meaning in CUDA builds. AMD configuration accepts
portable aliases and legacy DeepStream memory selections where their behavior is
unambiguous.

Every backing allocation privately tracks its backend, device, planes, pitches,
offsets, ownership, and external-memory handle. No public reserved fields are
repurposed. Reference-counted backing identity uses device-address intervals,
DMA-BUF identity, and batch-storage identity, rather than only the original
`NvBufSurface` address. Internal shallow-copy and demux, mux, and inference view
construction migrate to explicit borrowed-view helpers that retain the backing
allocation. Unregistered application pointers are validated with
`hipPointerGetAttributes` and treated as caller-owned. Registry locking and
interval-lookup overhead are measured. Tests cover synthetic, sliced, and
mixed-source surfaces and retain demuxed frames and inference crops beyond
upstream buffer release.

No hidden per-surface pending-sync state is inferred from copied structures.
Synchronous entry points complete their GPU work before returning; an async
entry point's returned synchronization object is the sole completion token.
Cross-device and cross-backend operations are validated rather than reinterpreted.

A versioned `DsGpuExternalSurfaceDesc` carries structure size/version, backend,
DRM format, multiple object FDs and modifiers, per-plane object indices, pitches,
offsets, sizes, ownership, and synchronization FDs. New accessor APIs preserve
all existing enum values and public structure layouts. Imported linear surfaces
report the neutral GPU-device alias of `NVBUF_MEM_CUDA_DEVICE` with `dataPtr`
and plane fields valid; Jetson-only memory types fail explicitly. The FD remains
in the new descriptor rather than making `bufferDesc` valid in a CUDA_DEVICE
branch. Multi-object or tiled layouts are converted into the canonical pool
before projection. The legacy one-FD `NvBufSurfaceMapParams` never describes a
multi-object VA-API surface.

`NvBufSurfTransform` operations accept a HIP stream through the neutral session
API. Synchronous entry points wait exactly as their contracts require; async
entry points return a HIP-event-backed synchronization object. CPU mapping waits
for pending writes. Destruction waits or records safe ownership transfer so
in-flight work cannot outlive imported memory.

PR2 includes an explicit table for every `NvBufSurfaceMemType`, all public
surface/transform entry points, thread-local session behavior, and the format ×
operation × filter matrix. `NVBUF_MEM_DEFAULT` maps to GPU device memory on AMD;
Jetson-only types return the documented unsupported error. Every interpolation
`Algo1–4` is mapped to a measured HIP algorithm or rejected explicitly.

A conformance harness first records the NVIDIA implementation's pitch/alignment,
chroma siting, color matrix/range, ROI rounding, mapping, copy, transform, and
composite behavior on an NVIDIA host. AMD results use the same vectors and
tolerances. Shared-code PRs cannot merge with the NVIDIA conformance job
unverified.

### 4.3 Zero-copy interoperability gate

The canonical AMD video-frame pool owns VA/DRM-allocated, linear, single-object
surfaces. Each pool buffer is imported into HIP once and cached. Decode lands in
that pool through VA VPP or a GPU copy as the correct baseline; direct decoder
surface import is a later gated optimization. The encoder consumes the pool's
VA surface, so no HIP-allocation-to-DMA-BUF export API is required.

Before codec and pipeline parity is claimed, PR0A must complete this spike:

1. Match the HIP device and VA render node by PCI BDF and allocate the canonical
   pool with a linear DRM modifier.
2. Decode H.264 and transfer the decoded frame into the canonical pool. Test
   direct import separately to establish whether it is a valid optimization.
3. Call `vaSyncSurface` before HIP reads, duplicate and transfer required FDs,
   and cache one HIP import per pool buffer.
4. Run HIP color conversion and MIGraphX inference without a host tensor copy.
5. Record HIP completion and wait for it before VA encode or display consumption
   unless a demonstrated fence-FD interoperability path exists. Report the
   synchronization cost.
6. Encode from the pool's VA surface and decode the result again. Verify frame
   contents, timestamps, event ordering, pool reuse, FD closure, and cleanup.

A non-linear modifier requires VPP de-tiling; `num_objects != 1` requires GPU
staging into the canonical pool. Renegotiation destroys import caches after all
outstanding views complete. FD ownership is explicit at every boundary, and pool
reuse waits for all consumers. PR0A also covers multi-stream operation, P010,
resolution changes, pool exhaustion, writable-copy-on-write handling for
in-place OSD, teardown under load, and a 10,000-iteration import/release leak
loop.

Direct sharing, GPU staging, and host staging are distinct measured states
reported through element properties, statistics, and bus messages rather than
falsely encoded in pad caps. Host staging prevents the zero-copy ledger entry
from passing.

### 4.4 Cross-process and RDMA transport

Replace native-structure serialization and single-FD caches with a versioned
wire contract containing backend, allocation identity, descriptor version,
format/modifiers, plane layout, object FDs, and fence FDs. HIP IPC handles are
backend-tagged and never placed in a CUDA IPC field. FD reuse, mapping-cache
generation, disconnect, and peer rejection are covered by two-process tests.
ROCm-enabled UCX is a separate dependency from CUDA-enabled UCX; GPU RDMA is
claimed only after two-host tests demonstrate registered HIP memory and fence
ordering. A system-memory transport can provide functional messaging with an
explicit copy, but it does not pass the zero-copy or RDMA ledger entries.

### 4.5 GStreamer memory contract

AMD retains `video/x-raw(memory:NVMM)` and the existing mapped
`NvBufSurface`-in-`GstMemory` representation so vendor-neutral elements require
no parallel buffer API. PR2 reimplements the binary `libnvdsbufferpool` allocator
and pool, including `GstNvDsBufferPool`, the `nvds` allocator,
`GstBufferPoolOptionNvDsMeta`, pool configuration keys, and the `NV_BUF` qdata
magic. The separate source-built `libnvdsgst_bufferpool` remains a distinct API.

A VA/DMABuf-to-NVMM bridge holds a reference to the parent `GstBuffer` and its
canonical VA/DRM pool allocation until every NVMM view and GPU consumer is
released. It constrains `drm-format` to the negotiated linear single-object
layout and invalidates imports on renegotiation. Mapping, writability,
copy-on-write, timestamps, and GstMeta ownership follow the existing pool
contract. In-place elements such as OSD never mutate a shared decoder surface
without making it writable.

PR2 enumerates every pad template and validates caps negotiation with unmodified
NVMM consumers, including `dsexample`, in an AMD pipeline. Tests verify that a
mapped NVMM buffer has exactly the expected `NvBufSurface` representation and
that VA-only `VAMemory`/`DMABuf` caps remain confined to the adapter boundary.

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
Create TensorRT-free `nvdsinfer_custom_parser.h` for portable output-parser
declarations and include it from the legacy `nvdsinfer_custom_impl.h`; guard the
TensorRT-only declarations for CUDA builds. Split DBSCAN utilities from TensorRT
model builders, TLT decoding, preprocessing CUDA/NVTX declarations, and engine
creation. PR1 records a per-header disposition for every CUDA/TensorRT-typed
public header, including mask, OSD, OBB, Warp360, logger, preprocessing, and DS3D
interfaces. Existing include paths continue to work for CUDA consumers.

A pointer-sized `DsGpuStreamHandle` is the neutral public stream type. The legacy
`NvBufSurfTransformConfigParams.cuda_stream` keeps its existing type, size, and
offset and is valid only for CUDA callers; AMD callers use the neutral session
API, and a non-NULL legacy AMD value is rejected. Compile every `includes/*.h`
standalone on a ROCm-only host, build stock parsers without TensorRT, and run
`static_assert` plus abidiff layout checks across backends.

TensorRT-specific public custom model-builder interfaces remain available to
CUDA custom plugins and produce a clear AMD diagnostic before any candidate
library is loaded. Portable custom output parsers continue to work unchanged
when their tensor dependencies are portable. All configured parser, tracker,
GStreamer, and inference plugins use trusted backend-specific search paths and a
pre-load compatibility manifest plus an ELF dependency check; a library is
rejected before constructors can load a different GPU runtime. Post-load process
audits and stale-registry tests verify that no dependency escaped the boundary.

### 5.2 MIGraphX behavior

- Load ONNX directly; optionally load a validated MIGraphX serialized program
  cache through `model-engine-file` with a distinct documented format. When an
  existing config supplies both a TensorRT cache and ONNX, AMD uses ONNX and
  logs that the backend-specific cache is inapplicable. A TensorRT-only config
  fails before model deserialization.
- Support static and configured dynamic batches, FP32, FP16, prequantized INT8
  ONNX, input/output binding order, tensor metadata, and asynchronous output
  copies. MIGraphX's fixed-shape representative-data INT8 calibration is a
  separate workflow with declared symmetric per-tensor coverage; TensorRT
  calibration tables and entropy calibration are rejected explicitly.
- Key compiled-program caches by model digest, full input shapes, dynamic-shape
  profile, batch, precision, calibration/preprocessing and quantization settings,
  actual kernel precision, MIGraphX version, and GPU architecture.
- Compile a bounded admissible shape set at initialization. Partial batches use
  a compiled specialization or explicit padding; runtime cold-shape compilation
  is opt-in. A per-device memory budget, LRU eviction only for idle programs,
  single-flight compilation, and bounded compile queues prevent resource
  exhaustion. Each execution lane owns a MIGraphX program/context and serializes
  submission because async submission changes the context queue. Live
  replacement retains old contexts until their GPU events complete.
- Recover output names from ONNX `graph.output` order and validate positional
  MIGraphX outputs against it. Define per-execution output shapes, allocation
  bounds, strides, logical lengths, binding names, and parser-visible metadata.
  Normalize data-dependent
  outputs such as NMS into a bounded legacy layout where required, and reject a
  legacy fixed-layout parser for a dynamic layer it cannot represent.
- Pin the MIGraphX version and probe its actual asynchronous queue behavior.
  Establish event ordering with the caller's HIP stream using that version's
  verified mechanism rather than assuming direct execution on the caller queue.
  Pass external input/output buffers with offload copies disabled. Inspect every
  compiled specialization and execution trace for host operations and
  `sync_stream`. Permit only documented control/shape transfers; reject or
  replace host tensor staging and CPU/reference tensor operators, naming each
  offending operator. Test alternating partial batches, multiple inputs, zero
  detections,
  variable detection counts, concurrent streams, cold shapes, eviction, and live
  replacement.
- Report unsupported ONNX operators and engine-specific configuration precisely.
  CPU execution is never selected silently for an unsupported GPU model.

Model-preparation scripts gain an AMD path that produces or consumes ONNX and
MIGraphX artifacts. TAO/TLT and TensorRT-only models require a portable ONNX
export or a documented AMD model conversion produced from the same model
source. TensorRT plugin behavior is ported to a supported MIGraphX operator,
HIP pre/post-processing, or another AMD execution backend where required by the
ledger. Substituting a different model does not qualify as model parity.

An operator-coverage spike precedes broad plugin migration. There is no assumed
ONNX Runtime ROCm fallback: current ONNX Runtime releases have removed that
execution provider, and its MIGraphX provider shares MIGraphX coverage. An
uncovered operator requires a demonstrated HIP implementation or graph rewrite,
or an additional explicitly version-pinned AMD GPU engine with its own device,
stream, operator-assignment, and numerical tests. Any CPU execution-provider
fallback is disabled.

### 5.3 Triton inference server

Treat `nvdsinferserver` as a distinct workstream. Pin and build a Triton server
distribution with demonstrated ROCm backends (MIGraphX, ROCm PyTorch, Python,
and required custom backends), preserving model-repository and model-mux
semantics. TensorRT-plan repositories require AMD backend configs produced from
the same model source. Implement remote gRPC with explicit system-shared-memory
or host-copy accounting; CUDA IPC registration is never reused for HIP. Local
HIP shared memory is enabled only when both client and server implement the
same versioned handle and fence contract.

Build and execute real in-process and remote servers with ensembles, custom
pre/postprocessors, dynamic batching, and model replacement. Verify the complete
server dependency closure for NVIDIA libraries and test every transport's copy
behavior. A link-time dummy `libtritonserver.so` never counts as runtime
validation. If a supported in-process AMD server cannot be produced, that
portable parity entry remains open rather than being replaced silently by a
remote-only result.

## 6. Media, plugins, and GPU libraries

### 6.1 Codec adapters

AMD adapters preserve the DeepStream decode/encode element contracts while using
VA-API codec elements internally. They translate supported properties, caps,
DRM formats, timestamps, force-key-unit events, draining, errors, and dynamic
resolution changes. PR0A publishes a per-property table: implemented, emulated,
accepted no-op, or accepted only for the default value. Existing application
writes such as `drop-frame-interval`, `num-extra-surfaces`, `cudadec-memtype`,
and `gpu-id` must not fail merely because the backend changed; unsupported
non-default behavior fails with a named error.

The adapter's element class, factory name, and rank are specified, including
selection through `uridecodebin`/`decodebin` when downstream requests NVMM. Map
HIP ordinal to DRM render node by PCI BDF against `/sys/class/drm/renderD*` so
multi-device systems cannot accidentally select an iGPU or the wrong dGPU.
Evaluate rocDecode as the decode core in PR0A because it already demonstrates
VA-to-HIP import and parser control; adopt it where it satisfies the property
and frame-pool contract, with GStreamer VA elements as the alternative.

The implementation maps each codec/profile/level separately. The initial host
has VA-API H.264, H.265, VP9, AV1, and JPEG decode and H.264, H.265, and AV1
encode factories; availability is probed at runtime rather than assumed for all
AMD GPUs. Acceptance includes actual decode/encode/decode round trips, not only a
DMA-BUF sink.

The AMD display adapter covers windowed and headless rendering, DRM/EGL
negotiation, timestamps, and shutdown. Applications that require `memory:NVMM`
receive an AMD allocator/caps implementation and are tested through decodebin
and autoplug selection. JPEG decode uses rocJPEG where supported. JPEG encode
uses an explicit RPP/HIP color conversion plus libjpeg-turbo host encode, with
quality and 4:4:4/4:2:0 sampling tests; its host stage is reported and never
counted as zero-copy hardware JPEG encode.

### 6.2 Image and stream operations

Implement AMD backends for the shared operations used by stream mux/demux,
video convert, tiler, blender, preprocessing, postprocessing, segmentation,
OSD, dewarping, video templates, and test sources:

- pitch/layout/color conversion and crop/resize/scale;
- letterboxing, normalization, mean subtraction, channel reorder, and batching;
- composition, alpha blending, rotation, mirroring, and warping;
- masks, boxes, text, oriented boxes, and segmentation visualization;
- GPU buffer pools, caps features, and GstMeta ownership across element boundaries.

HIP kernels are the primary implementation for NV12/RGBA, separate per-frame
allocations, pitches, ROIs, transforms, conversion, and composition. RPP is used
only after PR0A proves a specific contiguous four-dimensional tensor operation
with supported channel count/data type, one-stream/one-batch handle semantics,
no extra copy, and no hidden synchronization. hipBLAS/hipFFT and other ROCm math
libraries replace their CUDA counterparts only through explicit build and API
mappings.

### 6.3 Tracking, analytics, and specialized components

Port IOU/NvSORT/DeepSORT/NvDCF/ReID/Segmenter and related frame transforms while
keeping tracker configuration and metadata contracts. Replace VPI, NPP, CUFFT,
CUBLAS, and TensorRT dependencies with audited RPP/HIP/hipFFT/hipBLAS/MIGraphX
operations. Warp-size assumptions receive focused tests on AMD wave32 and any
additional supported target architectures. VPI's closed DCF localise/update step
requires an actual HIP algorithm implementation, not a library rename; compare
MOTA, IDF1, and ID switches against recorded CUDA trajectories on the same
sequences.

Vendor-neutral messaging, serialization, REST, analytics, and Service Maker code
continues to compile shared. Their GPU-facing buffer and tensor adapters are
ported and tested independently. `nvds_stats` gains an AMD SMI implementation,
and REST/multi-URI monitoring tests verify the same units and missing-metric
behavior on an AMD-only host.

Audio inference and log-mel transforms, ReID optimization profiles, DS3D
CUDA/OpenGL interop, optical flow, vision/text encoders, Sparse4D ROCm LibTorch,
V2X repositories, custom TAO parsers, and the external OCR submodule each have
an implementation prerequisite scheduled before the applications that consume
them. Each receives model provenance, external SDK and hardware requirements,
an AMD dependency closure, and an end-to-end test. No component disappears
silently from the AMD build summary or is counted through a stub.

## 7. Python, applications, packaging, and containers

- Build `pyservicemaker` against the selected backend and run its existing test
  suite plus AMD buffer/tensor interoperability tests in a backend-specific
  Python environment with a matching RPATH.
- Implement DLPack `kDLROCM`/`kDLROCMHost`, accurate CPU device reporting,
  strides/byte offsets, ownership, and producer/consumer HIP-stream
  synchronization. Test bidirectional ROCm PyTorch exchange on nondefault
  streams, noncontiguous tensors, and early producer destruction; reject CUDA
  pointers and incompatible devices explicitly. DLPack is the portable AMD
  contract. `__cuda_array_interface__` remains CUDA-only unless a separately
  probed CuPy-ROCm compatibility adapter explicitly defines its HIP meaning;
  test both torch-rocm and CuPy-ROCm through DLPack.
- Add an AMD execution path for `deepstream_libraries`: HIP-aware tensors, RPP
  image operations, rocJPEG/VA-API media, and MIGraphX or ROCm PyTorch inference.
  Preserve public batching, layout, synchronization, and pipeline behavior.
  PR12 includes a per-dependency replacement/version table: TensorRT→MIGraphX,
  CUDA PyTorch→ROCm PyTorch, NVTX→ROCtx, CVCUDA→HIP/RPP operations,
  NvImageCodec→rocJPEG/libjpeg, and PyNvVideoCodec→VA-API/rocDecode. `pycuda`
  code migrates to the selected HIP Python binding or native extension with
  explicit stream and pointer tests.
- Add ROCm backend templates and schema/docs/tests to Inference Builder when its
  generated pipelines select inference or GPU media operations. Make base-image,
  dependency, parser-build, device-exposure, and test-runner configuration
  backend-aware; AMD containers use `/dev/kfd` and `/dev/dri` without NVIDIA
  container tooling.
- Update sample/reference/TAO applications and their configs to select portable
  AMD elements and models automatically while retaining explicit overrides.
- Split NVIDIA runtime assets from portable sample data. Add ROCm dependency
  checks, AMD package metadata, install/uninstall logic, and an AMD Docker build
  with `/dev/dri` and `/dev/kfd` device setup. Use a clean AMD staging manifest
  rather than copying an NVIDIA install tree or its prebuilt Sparse4D libraries.
- Before PR1, record a license determination for the NVIDIA SDK agreement and
  every sample/model/stream, including whether AMD use and redistribution are
  permitted. Record source provenance and license material per asset and ship an
  AMD package license plus third-party notices. Openly licensed replacement
  streams/models can test generic pipeline operation, but exact model parity
  remains unresolved if an original asset cannot be used. Validate an AMD
  package on a fresh host with no NVIDIA artifact bundle, installation tree, or
  `LicenseAgreement.pdf` dependency.
- Produce separate CUDA and ROCm package identities, launch environments,
  GStreamer registry files, and Python environments. Record backend, ROCm
  version, GPU architecture, and dependency versions in package manifests and
  diagnostics. Test both installation orders, concurrent backend processes,
  upgrades, and removal of either backend while the other remains operational.
- Update `AGENTS.md`, build guides, component READMEs, skills, and example prompts
  whenever behavior or workflow changes.

## 8. Worktree and PR sequence

Every row is implemented in its own worktree and branch based on the latest
integration branch. Large rows are split into smaller PRs without combining
unrelated major tasks. Each PR updates the parity ledger and relevant docs.

| PR | Major task | Required exit evidence |
|---|---|---|
| 0 | This architecture and parity plan | Two independent Kimi max-effort design reviews reach no findings. |
| 0A | VA/HIP, MIGraphX, RPP, and rocDecode feasibility spikes; capability manifest | Canonical-pool import and codec round trip; every ledger model compiled by shape/precision with graph/trace inspection; RPP operation-fit results; recorded go/no-go decisions and license determination. |
| 1 | Full baseline/CUDA-symbol inventory, backend build rules, isolated staging, component ledger, test harness | Reconcile every baseline source; clean CUDA regression; backend-state isolation tests; enforced JUnit/artifact-digest runner; NVIDIA surface conformance vectors and numeric tolerances. |
| 2A | GPU runtime, device/stream/event/memory abstractions | CUDA/HIP unit tests, callbacks, textures/arrays/GL/IPC dispositions, managed-memory and peer probes, backend ELF tags, no NVIDIA dependencies. |
| 2B | `NvBufSurface`, external descriptors, distinct pools, NVMM/GstMemory bridge | Entry-point/memType tables, synthetic/shallow-view and lifetime tests, caps tests with unmodified `dsexample`, canonical-pool and 10k import/release tests. |
| 2C | `NvBufSurfTransform`, conversion, composite, session semantics | NVIDIA conformance comparison, every format×operation×filter disposition, async/sync and thread-local tests, numerical golden images. |
| 3 | VA-API codecs, display, JPEG, NVMM/caps/autoplug adapters | Codec round trips, property/caps/timestamp/dynamic-source tests, windowed/headless display, JPEG quality/sampling, zero-copy decode-to-transform evidence. |
| 4 | Core image/stream operations, both mux implementations, demux, convert, tiler, blender, IPC/UCX | Per-format golden-image tests, batching/caps/metadata tests, multi-stream stress, two-process FD/fence tests, supported two-host ROCm UCX tests. |
| 5 | Engine-neutral inference/public-header refactor and MIGraphX backend | AMD-only header/parser builds; TensorRT regression; bounded-cache, dynamic-output, partial-batch, FP32/FP16/INT8, compiled-graph/trace, async, concurrency, and custom-parser tests. |
| 6 | HIP image kernels, pre/postprocess, OSD, segmentation, dewarp, templates | Kernel parity suites and end-to-end visual/tensor comparisons. |
| 7 | Trackers, ReID, analytics, model mux, inference evaluation, AMD SMI telemetry | Tracker MOTA/IDF1/ID-switch and metadata tests, ROCm math coverage, REST/monitoring tests, multi-stream tracking pipeline. |
| 8 | Triton server, gRPC, shared-memory transports, repositories, ensembles | Actual in-process/remote AMD server executions, model replacement, custom processors, transport-copy and dependency-closure tests. |
| 9 | Source4 and primary sample/reference/TAO application parity | Four-stream decode/inference/tracker/secondary-inference/tiled-output sanity test with newly installed AMD binaries; workload prerequisites complete first. |
| 10 | Service Maker and `pyservicemaker` | Existing C++/Python tests with enforced exit results, ROCm DLPack/stream/lifetime tests, YAML graph parity. |
| 11 | Audio, specialized video, DS3D, optical-flow, vision, Sparse4D, external submodules, custom-model components | Component-specific prerequisites and AMD end-to-end tests; complete ledger disposition without stubs. |
| 12 | `deepstream_libraries` and Inference Builder | Python unit/integration tests, representative media/inference runs, generated AMD containers without NVIDIA tooling. |
| 13 | Packaging, Docker, install/uninstall, diagnostics, final documentation | Clean fresh-host AMD package/container tests, coexistence/install-order/removal tests, license/provenance audit, CUDA package regression, final parity audit. |

Dependencies are sequential where a PR consumes earlier runtime interfaces.
PR2A, PR2B, and PR2C are separate worktrees and PRs. Independent work may
proceed in parallel worktrees, but each is rebased and revalidated immediately
before merge. Every PR touching shared code requires a passing NVIDIA-host
build/conformance job and an AMD-host job; an unverified required job blocks
merge rather than being reported as success.

## 9. Review protocol for every major task

1. Run focused local validation and inspect the complete diff.
2. Open a PR targeting `user/colivier/DeepStream-amd` with test evidence and
   updated ledger entries.
3. Request a read-only review from two independent Kimi agents of the same
   model type as the orchestrator, each at maximum reasoning effort. One reviews
   architecture/API/concurrency and the other reviews correctness/build/test
   coverage; both may inspect the whole diff.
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

- Build affected CUDA and AMD targets from clean worktrees and verify backend-
  fingerprinted objects/state cannot be reused across backend, architecture,
  toolchain, version, or install-root changes.
- Run existing tests plus focused unit/golden/integration tests through a
  machine-enforced result aggregator. Test runners use `set -euo pipefail` or
  equivalent, propagate failures, reject an empty test selection, and bind JUnit
  results to source and installed-artifact digests. Fix the existing Service
  Maker test script's unconditional-success behavior before relying on it.
- Inspect AMD ELF dependencies and runtime loader paths for accidental CUDA,
  TensorRT, NVIDIA VPI, NVML, or `/opt/nvidia` leakage. Exercise stale registries
  and explicitly configured wrong-backend custom libraries.
- Verify unsupported options fail explicitly and no GPU operation silently falls
  back to host execution.
- Exercise allocation/copy/map/transform/inference destruction under active
  asynchronous work and repeated pipeline construction/teardown.

### Baseline numerical tolerances

PR1 records these defaults per operation and tightens them where the CUDA
reference is more precise: integer color/copy operations exact or within 1 LSB
per channel; bilinear resize PSNR at least 50 dB with no edge/ROI outliers;
FP32 tensor outputs `rtol=1e-4, atol=1e-5`; FP16 outputs `rtol=1e-2, atol=1e-3`.
Detector mAP differs by at most 0.5 percentage points, classifier top-1 by 0.1
point, segmentation mIoU by 0.5 point, and tracker MOTA/IDF1 by 1 point with no
more than 2% additional ID switches against the pinned CUDA baseline. Loosening
a workload threshold requires both reviewers and recorded distributional
evidence; averaging cannot hide per-frame or per-class regressions.

### Full AMD acceptance pass

Run from a clean checkout and isolated install root:

```bash
GPU_VENDOR=amd ROCM_PATH=/path/to/rocm DS_ROOT=/path/to/amd-root \
  bash build/build.sh --stage-only --package
```

`--stage-only` is a new PR1 mode that installs only beneath `DS_ROOT` and the
package staging directory. It does not run system alternatives, write linker
configuration, clear user caches, or install into system Python. The AMD
launcher sets backend-specific `LD_LIBRARY_PATH`, `GST_PLUGIN_PATH`,
`GST_PLUGIN_SYSTEM_PATH_1_0`, `GST_REGISTRY`, `PYTHONPATH`/virtual-environment,
and model-repository paths. Separate package validation explicitly tests the
opt-in system-integration path and its uninstall behavior.

Then run the complete ledger, including:

- source4 with four active sources and validated inference/tracker metadata;
- single- and multi-stream dynamic-source, mux/demux, tiler, OSD, encode/decode;
- detector, classifier, segmentation, instance-mask, and custom tensor parser;
- primary/secondary inference, tracking/ReID, analytics, messaging, and REST;
- Service Maker C++/Python and YAML graph applications;
- supported specialized and `deepstream_libraries` workflows;
- both legacy and new stream-mux implementations under their shared factory
  names, with independent backend-root fixtures and registries;
- multi-GPU/P2P tests on a multi-GPU AMD host before that ledger entry passes;
- compiled-graph and execution-trace inspection for every supported model shape
  and precision, rejecting prohibited host tensor operations;
- pinned CUDA reference outputs, per-operation numerical tolerances, detector
  mAP/recall, classifier accuracy, segmentation IoU, and tracker identity/HOTA
  or MOTA thresholds recorded per workload rather than frame-visual checks only;
- a two-hour four-stream stress run, 100 dynamic add/remove cycles, and 100
  pipeline restarts. After warm-up, retained host/device memory growth must be
  below the smaller of 5% or 64 MiB, with no new sanitizer, GPU, or FD-leak
  errors; any threshold exception is workload-specific and reviewed.

Run the repository's standard NVIDIA build/package and source4 sanity test on an
NVIDIA host after shared-code changes. A result is marked unverified when the
required hardware or external SDK is unavailable; it is never counted as passed.

### Final parity audit

The final PR includes generated ledger summaries, exact commands and versions,
build/package logs, runtime results, known hardware-specific differences, and a
bidirectional audit proving that every tracked, optional, release, dynamic, and
documented component has a ledger disposition. Every AMD-installed target has a
reviewed source implementation and valid runtime dependencies, and every
portable baseline target is implemented and tested or visibly unresolved. Any
unresolved portable entry keeps the overall port incomplete in the final status.
