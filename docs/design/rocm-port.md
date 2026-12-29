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

- GStreamer element names, pad capabilities, properties, events, queries,
  signals, actions, and metadata.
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
- `owner_pr`, `depends_on`, platform applicability, required assets, and status;
- every factory property, event, query, signal, action, caps field, public entry
  point, format, datatype, filter, and algorithm with default/non-default
  baseline behavior;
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

NVIDIA-only entries fail explicitly if requested in an AMD build. Rejected,
no-op, unimplemented, or untested portable behavior remains an open parity entry
with an owner and prevents a full-parity declaration.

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
offsets, ownership, external-memory handle, and consumer leases. No public
reserved fields are repurposed. Reference-counted backing identity uses
device-address intervals, DMA-BUF identity/generation, and batch-storage
identity. Unregistered application pointers are validated with
`hipPointerGetAttributes` and treated as caller-owned. Registry locking and
interval-lookup overhead are measured.

Each borrowed view has a control block owning a deep copy of its selected
`NvBufSurfaceParams[]`, independent mapping state, and references to every frame
backing and parent `GstBuffer`. Supported secondary objects are retained;
unsupported ones reject view creation. Top-level device, memory type, and
contiguity are recomputed for mixed/nonadjacent views. Parent and sibling
map/unmap operations cannot overwrite each other's state. Tests cover synthetic,
sliced, mixed-source, and concurrent-mapping views plus retention beyond
upstream release.

Async operations register completion-backed consumer leases against every input
and output backing before enqueue. Returned sync objects share those leases;
they are caller-visible completion handles, not the only internal references.
CPU mapping and destruction locate backing writers through the registry and
drain them before proceeding; an unregistered pointer uses a documented
whole-device synchronization baseline. Pool reuse drains all HIP/VA/GL/peer
leases. A null transform `sync_obj` blocks before return as required by the
legacy API. Cross-device and cross-backend operations fail explicitly.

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

`drm-format` caps are allocator preferences, not layout proof. Validate every
acquired buffer's `VADRMPRIMESurfaceDescriptor`: `num_objects == 1`, every plane
`object_index == 0`, layer/plane counts, modifier, pitch, offsets, and extents
within the object. Same-caps multi-object buffers take the staging path and have
a dedicated negative test.

`NvBufSurfTransform` operations accept a HIP stream through the neutral session
API. HIP-to-VA/DRM/GL handoffs record events with
`hipEventRecordWithFlags(..., hipEventReleaseToSystem)` or use
`hipStreamSynchronize` as the correctness baseline. `hipEventReleaseToDevice`
and `hipEventDisableSystemFence` are forbidden on these paths;
`hipStreamWaitEvent` alone is insufficient. Each new VA-produced generation
calls `vaSyncSurface` before enqueueing HIP reads. Test alternating VA/HIP
writers through VA readback and display.

PR2 includes an explicit table for every `NvBufSurfaceMemType`, all public
surface/transform entry points, thread-local session behavior, and the format ×
operation × filter matrix. `NVBUF_MEM_DEFAULT` maps to GPU device memory on AMD;
Jetson-only types return the documented unsupported error. Every interpolation
`Algo1–4` receives a measured HIP implementation; an unsupported portable
algorithm remains an open parity entry rather than a passing rejection.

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
3. Call `vaSyncSurface` before HIP reads. Export canonical surfaces with
   `VA_EXPORT_SURFACE_READ_WRITE`; use `hipExternalMemoryHandleTypeOpaqueFd` as
   the baseline, import/map the complete object, derive planes from the VA
   descriptor, and close exported FDs after successful import. VMM/DMA-BUF
   handle variants are separate probes.
4. Run HIP color conversion and MIGraphX inference without a host tensor copy.
5. Record a system-scope HIP event and wait for it before VA encode or display,
   or use `hipStreamSynchronize` as the baseline. Report synchronization cost.
6. Encode from the pool's VA surface and decode the result again. Verify frame
   contents, timestamps, event ordering, pool reuse, FD closure, and cleanup.

After leases drain, release the mapped HIP pointer, destroy the HIP
external-memory handle, then destroy VA wrappers/native surfaces in ownership
order. The 10,000-iteration test checks mappings and FD counts throughout.

A non-linear modifier requires VPP de-tiling; `num_objects != 1` requires GPU
staging into the canonical pool. Renegotiation destroys import caches after all
outstanding views complete. FD ownership is explicit at every boundary, and pool
reuse waits for all consumers. PR0A also covers multi-stream operation, P010,
resolution changes, pool exhaustion, writable-copy-on-write handling for
in-place OSD, teardown under load, and a 10,000-iteration import/release leak
loop.

“Zero-copy” means the same backing allocation identity from producer through
consumer. VPP de-tiling or HIP staging is reported as **zero-host-copy**, with
device-copy counts and bytes, and does not pass the zero-copy entry. Host
staging is a third state and passes neither. These states are reported through
element properties, statistics, and bus messages rather than pad caps.

### 4.4 Cross-process and RDMA transport

Replace native-structure serialization and single-FD caches with a versioned
wire contract containing backend, allocation identity/generation, descriptor
version, format/modifiers, plane layout, batch composition, timestamps, flags,
chroma/colorimetry, SEI and ancillary metadata, object FDs, and fence records.
HIP IPC handles are backend-tagged and never placed in a CUDA IPC field.

The selected HIP external-semaphore API is unsupported on Linux, so the initial
protocol is synchronous at the sender boundary: complete a system-scope HIP wait
before sending and require generation-tagged consumer-release acknowledgements
before pool reuse. A fence record has kind, access mode, generation, timeline
point where applicable, and close ownership; FDs use `SCM_RIGHTS`/`GUnixFDList`.
Typed sync-file/DRM-syncobj fences are enabled only after a demonstrated
implementation; `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` is not a HIP-event converter.

Validate truncation, length/count overflow, FD count, metadata preservation,
reordering, disconnect during frames, FD reuse, and peer rejection in two-process
tests. ROCm-enabled UCX is separate from CUDA-enabled UCX; GPU RDMA requires
two-host registered-HIP-memory and ordering tests. System-memory transport can
provide functional messaging with explicit copies but passes neither zero-copy
nor RDMA entries.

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
layout and invalidates imports on renegotiation. Mapping, timestamps, and GstMeta
ownership follow the existing pool contract. Writability is decided from private
backing identity and exclusive leases. A shared buffer requires a deep copy of
the complete parameter array and every GPU plane into a new canonical
allocation; copying the `NvBufSurface` descriptor alone is insufficient. Define
allocator `mem_copy`/`mem_share`, require distinct DMA-BUF identities and
unchanged source pixels, and run OSD through `prepare_output_buffer` or disable
passthrough so detachment precedes every write.

PR2 enumerates every pad template and validates caps negotiation with an
unmodified, genuinely vendor-neutral NVMM consumer fixture in an AMD pipeline.
The separately ported `dsexample` is tested later as an AMD integration workload,
including its neutral stream, transform, and mapping paths. Tests verify the
exact mapped `NvBufSurface` representation and confine VA-only
`VAMemory`/`DMABuf` caps to the adapter boundary.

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

A pointer-sized `DsGpuStreamHandle` is introduced in PR2A with the neutral public
session header. Versioned V2 callbacks/create structures carry it through
preprocessing, postprocess, video-template, DS3D, and transform interfaces while
retaining legacy CUDA layouts. Legacy AMD callbacks are default-stream-only;
unsupported nondefault-stream configurations fail rather than silently selecting
the default. `NvBufSurfTransformConfigParams.cuda_stream` keeps its CUDA type,
size, and offset and is valid only for CUDA callers.

Generate the public-header inventory recursively from repository and installed
manifests, covering `.h`/`.hpp`, DS3D, nvinferserver, plugin custom interfaces,
Service Maker, and installed `sources/` layouts. Compile each header standalone
with its proper language/include path on a ROCm-only host, build stock parsers
without TensorRT, and run `static_assert` plus abidiff layout checks. Compare
old-CUDA-SDK versus refactored-CUDA ABI as well as CUDA-versus-AMD source ABI.

TensorRT-specific public custom model-builder interfaces remain available to
CUDA custom plugins and produce a clear AMD diagnostic before candidate loading.
Portable custom output parsers retain their source contract. Repository DSOs are
constructor-free for backend selection and route every `dlopen`/ctypes load
through one checked loader with transitive dependency validation. The launcher
preflights every DSO in trusted GStreamer paths and its dependency closure before
process start, then uses origin-relative RPATHs, trusted paths, and a validated
registry. It sanitizes `LD_PRELOAD`, `LD_AUDIT`, and both versioned and
unversioned GStreamer path/registry variables. Direct NVML/NVTX loads move
behind the neutral runtime before consumers.

AMD DSOs require backend notes; legacy CUDA DSOs without notes use a
CUDA-only compatibility path after dependency validation. Old CUDA custom DSOs
must load on CUDA and be rejected on AMD. Tests include a constructor-only
wrong-backend dependency, poisoned environments/registries, old-CUDA fixtures,
and `/proc/self/maps` audits proving the wrong constructor never runs.

### 5.2 MIGraphX behavior

- Load ONNX directly; optionally load a validated MIGraphX serialized program
  cache through `model-engine-file` with a distinct documented format. When an
  existing config supplies both a TensorRT cache and ONNX, AMD uses ONNX and
  logs that the backend-specific cache is inapplicable. A TensorRT-only config
  fails before model deserialization.
- Support static and configured dynamic batches, FP32, FP16, and explicitly
  validated prequantized INT8 Q/DQ ONNX. Define accepted Q/DQ placement,
  zero-point, per-axis/per-tensor, activation/weight types, and output
  dequantization; reject unvalidated forms before compilation. Built-in INT8
  calibration is limited to fixed shapes, nonempty finite exactly shaped
  representative inputs in deterministic order, and MIGraphX's symmetric
  per-tensor max-abs `dot`/`convolution` coverage. TensorRT calibration tables,
  entropy calibration, and missing calibration inputs fail explicitly. Validate
  captured scales/operators and per-layer plus end-to-end accuracy.
- Use a checksummed versioned cache sidecar. Hash the ONNX graph and every
  external initializer/weights blob transitively, plus the ordered calibration
  corpus, quantization operator lists, full input shapes/profiles/batch,
  preprocessing, precision and actual kernel precision. Include fast-math,
  compile-mode, offload-copy, output-contiguity, MLIR/tuning/backend options,
  environment overrides, MIGraphX commit, HIP/compiler/MIOpen/rocBLAS versions,
  GPU architecture, and ABI identity. Validate loaded shapes, outputs, graph,
  and target; reject every mismatch before deserialization or execution.
- Compile a bounded admissible shape set at initialization. Exact-batch dynamic
  programs or exact compiled specializations are the default; runtime cold-shape
  compilation is opt-in. Padding is allowed only after proving per-sample
  independence and fixed per-sample output shape for the graph, using
  deterministic values, stripping padded outputs, and comparing against exact
  execution. Batch reductions, normalization, NMS, TopK, and global selection
  are presumed unsafe for padding.
- Enforce a per-device memory budget, LRU eviction only for idle programs with
  no returned-output aliases, cross-process single-flight compilation with
  atomic publication, and bounded compile queues. Isolate MIGraphX/MIOpen cache
  roots per backend. Disable affected MIOpen fusion or version/package its
  external problem cache because tuned fusion solutions are not fully serialized.
- Independently parse/load/instantiate every runtime MIGraphX program and GPU
  context; copied program handles do not define independent lanes. Pin one HIP
  stream to each lane and serialize its submissions. Stream switching is outside
  the initial AMD contract. Bridge caller producer streams into the lane and
  consumer streams out of it with recorded events.
- Record the pinned TensorRT engine's complete all-layer order for each
  reference model. Define a backend-neutral `bindingIndex` space, including the
  image-input index and input/output interleaving, and map MIGraphX outputs by
  exact ONNX `graph.output` name into that schema. Bind generated
  `main:#output_i` parameters by exact name and graph-output ordinal; never use
  unordered parameter-shape iteration. Keep host-buffer binding indices distinct
  from output-vector ordinals.
- Validate `shape.standard()` for every exposed output or insert an explicit HIP
  contiguous conversion. Unchanged generic raw-output/tensor-meta paths accept
  only dynamic batch with invariant per-frame dimensions and dense strides.
  Data-dependent outputs such as NMS require a fixed, bounded, packed legacy
  representation with compatible valid-count semantics; otherwise reject the
  affected raw/tensor path during initialization and leave its parity entry open.
- Define per-execution output shapes, allocation bounds, logical lengths, and
  parser-visible metadata within that public dense ABI. Test models whose
  TensorRT and ONNX output orders differ and unchanged positional custom parsers.
- Pass the known lane stream to `run_async` and record `inferDone` with
  `hipEventRecord` on that same stream immediately after successful submission.
  Queue D2D/D2H copies into DeepStream-owned output-pool buffers on an explicitly
  ordered stream and record `outputDone` after those copies. MIGraphX output
  arguments are not caller output parameters; retain execution inputs, returned
  arguments, programs, contexts, and streams through `inferDone`/`outputDone`.
  Do not reuse a lane's result/scratch storage before `outputDone`.
- Assign context-level sequence numbers and a FIFO of batch records.
  `dequeueOutputBatch()` waits on the FIFO head's applicable `outputDone`, never
  the first completed lane. DeepStream output storage remains valid and cannot
  recycle until `releaseBatchOutput()`; GPU completion alone does not release it.
  Preserve input-callback timings and prevent eviction while outputs alias
  program-owned storage. Test back-to-back/out-of-order execution, partial
  batches, pool exhaustion, parser retention, and destruction during copies.
- Pin the MIGraphX version and probe its asynchronous queue behavior. Pass
  external inputs with offload copies disabled; external output buffers receive
  subsequent copies unless a verified output-aliasing API exists. Audit compiled
  instructions statically and profile ordinary untraced execution with HIP/ROCm
  tooling for host operations and `sync_stream`. `run_trace` is prohibited as
  no-staging or performance evidence because it adds synchronization and host
  copies. Permit only documented control/shape transfers; reject or replace host
  tensor staging and CPU/reference tensor operators, naming each operator.
- Test alternating streams and independent lanes with nontrivial scratch,
  alternating partial batches, multiple inputs, zero detections, variable
  detection counts, cold shapes, eviction, and live replacement.
- Report unsupported ONNX operators and engine-specific configuration precisely.
  CPU execution is never selected silently for an unsupported GPU model.

PR1 and PR5 include a per-field/per-config-key contract for every
`NvDsInferContextInitParams` member: vectorized CHW2/CHW4/HWC8/CHW16/CHW32
packing, per-layer precision/device controls, preprocessed input tensors,
GPU-resident outputs and `disableOutputHostCopy`, automatic output-pool growth
and its memory cap, tensor dump/overwrite, dynamic properties, and warmup.
Compute precision is separate from binding I/O types; FLOAT, HALF, INT8, INT32,
INT64, UINT8, and BOOL-to-UINT8 mapping receive metadata/copy/parser tests.
Implement each behavior or reject it while leaving its portable parity entry
open; no property is ignored.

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

Treat `nvdsinferserver` as a distinct client/server workstream. Pin exact ROCm
server, core, backend, and client commits. Use the ROCm distribution's ONNX
Runtime backend with its MIGraphX execution provider unless a separately
implemented standalone backend passes the same tests; ROCm PyTorch, Python, and
required custom backends are pinned individually. PR0A includes an in-process
C-API/HIP-memory spike and validates generated `tritonserver.h` against the
selected server ABI. Build a matching AMD `libgrpcclient` without the NVIDIA
client SDK, CUDA IPC, or CUDA event dependencies, and audit both closures.

Use AMD-only backend and repository-agent directories under `DS_ROOT`, validated
before server creation. Add per-option dispositions for minimum CUDA compute
capability, CUDA memory pools, backend directories, and backend-specific
settings. Produce validated AMD configs for TensorRT and existing
`onnxruntime_onnx` repositories from the same model sources, preserving
model-repository and model-mux semantics without CPU fallback. Test with a
poisoned `/opt/tritonserver/backends` and NVIDIA client SDK absent.

Implement remote gRPC with explicit system-shared-memory or host-copy
accounting; CUDA IPC registration is never reused for HIP. Local HIP shared
memory is enabled only when client and server implement the same versioned
handle and fence contract. Build and execute real in-process and remote servers
with ensembles, custom pre/postprocessors, dynamic batching, and model
replacement. A link-time dummy `libtritonserver.so` never counts as validation.
An unsupported in-process AMD server leaves that portable parity entry open.

## 6. Media, plugins, and GPU libraries

### 6.1 Codec adapters

AMD adapters preserve the DeepStream decode/encode element contracts while using
VA-API codec elements internally. They translate supported properties, caps,
DRM formats, timestamps, force-key-unit events, draining, errors, and dynamic
resolution changes. PR0A publishes a per-property table: implemented, emulated,
accepted only for the default value, or rejected. A no-op is permitted only for
a setting provably behaviorless in every AMD configuration, with evidence.
Existing application writes such as `drop-frame-interval`, `num-extra-surfaces`,
`cudadec-memtype`, and `gpu-id` receive working behavior or an explicit error.
Rejected portable behavior leaves the corresponding parity entry open, and tests
validate observable behavior in addition to `g_object_set/get`.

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

PR0A adds a display spike for negotiated linear DMA-BUF import into the selected
GstGL/window-system path, system-scope HIP-write completion, multi-plane formats,
modifiers, headless surfaceless operation, and teardown. Generate the complete
NVIDIA display property/caps baseline and define sync/QoS, aspect ratio,
cropping, geometry, display selection, latency, EOS, and error behavior before
adapter parity. Applications requiring `memory:NVMM` receive the AMD
allocator/caps implementation and decodebin/autoplug tests.

Create a JPEG coding-process/input-format disposition matrix. Use rocJPEG for
supported baseline inputs and a validated libjpeg-turbo decode fallback for
progressive/gray and other accepted inputs unsupported in hardware; unresolved
formats remain open parity entries. JPEG encode uses explicit HIP color
conversion plus libjpeg-turbo host encode. Cover grayscale, quality/distortion,
4:4:4/4:2:0, restart markers, malformed streams, and dynamic resolution. Report
the host stage and never count it as zero-copy hardware JPEG encode.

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
- Pin supported DLPack versions and implement `kDLROCM`/`kDLROCMHost`, accurate
  CPU reporting, negotiated `max_version`/`dl_device`/`copy`, and versioned
  capsules. Require `used_dltensor` ownership transfer and exactly-once deleter
  invocation with correct GIL/finalization handling; explicitly reject
  unsupported copy/device requests. Validate lanes, bits, dimensions, strides,
  byte offsets, and overflow, and reject negative strides unless explicitly
  supported. Pass actual HIP stream handles and test nondefault streams,
  noncontiguous tensors, early producer destruction, and nonidentity
  `ROCR_VISIBLE_DEVICES` mappings with torch-rocm and CuPy-ROCm.
  `__cuda_array_interface__` remains CUDA-only unless a separately probed
  CuPy-ROCm adapter defines its HIP meaning.
- Add an AMD execution path for `deepstream_libraries`: HIP-aware tensors, RPP
  image operations, rocJPEG/VA-API media, and MIGraphX or ROCm PyTorch inference.
  Preserve public batching, layout, synchronization, and pipeline behavior.
  PR12 includes a per-dependency replacement/version table: TensorRT→MIGraphX,
  CUDA PyTorch→ROCm PyTorch, NVTX→ROCtx, CVCUDA→HIP/RPP operations,
  NvImageCodec→rocJPEG/libjpeg, and PyNvVideoCodec→VA-API/rocDecode. `pycuda`
  code migrates to the selected HIP Python binding or native extension with
  explicit stream and pointer tests. Define compatibility shims for every
  portable publicly exposed third-party tensor/stream/media interface. Add a
  pinned AMD TensorFlow path or leave that entry unresolved, and replace Nsight
  Systems/`nvidia-smi` paths with ROCprofiler/ROCtx and AMD SMI equivalents.
  Run complete existing test/benchmark matrices with NVIDIA Python packages
  absent.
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
- Before PR0A uses an asset, record a license determination for the NVIDIA SDK
  agreement and every sample/model/stream, including whether AMD use and redistribution are
  permitted. Record source provenance and license material per asset and ship an
  AMD package license plus third-party notices. Openly licensed replacement
  streams/models can test generic pipeline operation, but exact model parity
  remains unresolved if an original asset cannot be used. Validate an AMD
  package on a fresh host with no NVIDIA artifact bundle, installation tree, or
  `LicenseAgreement.pdf` dependency.
- Produce separate CUDA and ROCm package identities, launch environments,
  GStreamer registry files, and Python environments. AMD system integration does
  not write global alternatives, `deepstream.conf`, system Python, or shared
  caches; it installs only backend-named launchers and root-local files. NVIDIA
  add/remove operations touch only their own alternative entries. Prerm
  distinguishes upgrade from removal and never removes the other backend's
  packages or caches. Add dpkg ownership, interrupted-upgrade, concurrent-use,
  install-order, and removal tests.
- Copy staged sources into `DS_ROOT`, reject or resolve symlinks escaping the
  root, and include resolved files in the install manifest. Validate staged and
  packaged installations after renaming the checkout with both roots installed.
- Record backend, ROCm version, GPU architecture, and dependency versions in
  package manifests and diagnostics.
- Update `AGENTS.md`, build guides, component READMEs, skills, and example prompts
  whenever behavior or workflow changes.

## 8. Worktree and PR sequence

Every row is implemented in its own worktree and branch based on the latest
integration branch. Large rows are split into smaller PRs without combining
unrelated major tasks. Each PR updates the parity ledger and relevant docs.

| PR | Major task | Required exit evidence |
|---|---|---|
| 0 | This architecture and parity plan | Two independent Kimi max-effort design reviews reach no findings. |
| 0A | Preliminary model inventory; VA/HIP/GL, MIGraphX, RPP, rocDecode, and Triton C-API spikes; capability manifest | Create model inventory before tests; canonical-pool import, codec and display round trips; every inventoried model compiled by shape/precision with static-graph/untraced-profiler inspection; RPP fit; Triton ABI proof; go/no-go and license decisions. |
| 1 | Full baseline/CUDA-symbol inventory, backend build rules, isolated staging, component ledger, test harness | Reconcile every baseline source; assign `owner_pr`, `depends_on`, platform, assets, and validation status to every entry and reject unowned portable entries; clean CUDA regression; backend-state isolation; enforced JUnit/digest runner; NVIDIA conformance vectors. |
| 2A | GPU runtime, device/stream/event/memory abstractions | CUDA/HIP unit tests, callbacks, textures/arrays/GL/IPC dispositions, managed-memory and peer probes, backend ELF tags, no NVIDIA dependencies. |
| 2B | `NvBufSurface`, external descriptors, distinct pools, NVMM/GstMemory bridge | Entry-point/memType tables, synthetic/shallow-view and lifetime tests, caps tests with an unmodified vendor-neutral fixture, canonical-pool and 10k import/release tests. |
| 2C | `NvBufSurfTransform`, conversion, composite, session semantics | NVIDIA conformance comparison, every format×operation×filter disposition, async/sync and thread-local tests, numerical golden images. |
| 2D | Shared audio/DS3D core prerequisites and neutral telemetry/profiling | AMD `libnvdsgst_audio`, `libnvds_audiotransform`, DS3D common/GL interfaces, AMD SMI/ROCtx implementations, and consumer-ready dependency closure before PR4/PR5/Service Maker. |
| 3 | VA-API codecs, display, JPEG, NVMM/caps/autoplug adapters | Codec round trips, property/caps/timestamp/dynamic-source tests, windowed/headless display, JPEG quality/sampling, allocation-identity proof for zero-copy decode-to-transform. |
| 4 | Core image/stream operations, both mux implementations, demux, convert, tiler, blender, IPC/UCX | Per-format golden-image tests, batching/caps/metadata tests, multi-stream stress, two-process FD/fence tests, supported two-host ROCm UCX tests. |
| 5 | Engine-neutral inference/public-header refactor and MIGraphX backend | AMD-only header/parser builds; TensorRT regression; bounded-cache, dynamic-output, partial-batch, FP32/FP16/INT8, static-graph/untraced-profiler, async, concurrency, and custom-parser tests. |
| 6 | HIP image kernels, pre/postprocess, OSD, segmentation, dewarp, templates | Kernel parity suites and end-to-end visual/tensor comparisons. |
| 7 | Trackers, ReID, analytics, model mux, inference evaluation, AMD SMI telemetry | Tracker MOTA/IDF1/ID-switch and metadata tests, ROCm math coverage, REST/monitoring tests, multi-stream tracking pipeline. |
| 8 | Triton server, gRPC, shared-memory transports, repositories, ensembles | Actual in-process/remote AMD server executions, model replacement, custom processors, transport-copy and dependency-closure tests. |
| 9 | Source4 and core sample/reference application parity | Four-stream decode/inference/tracker/secondary-inference/tiled-output sanity test with newly installed AMD binaries; all prerequisites complete first. |
| 10 | Audio/specialized video, DS3D, optical-flow, vision, Sparse4D, `src/3rdparty`, config-only/vLLM/TAO applications, AutoMagicCalib, SAM2/YOLO tools, host provisioning, external submodules, custom models | Component-specific prerequisites and AMD end-to-end tests; every portable entry has an owner and complete disposition without stubs. |
| 11 | Service Maker and `pyservicemaker` | Full existing C++/Python audio/DS3D/core tests with enforced exit results, ROCm DLPack/stream/lifetime tests, YAML graph parity after all prerequisites. |
| 12 | `deepstream_libraries` and Inference Builder | Python unit/integration tests, representative media/inference runs, generated AMD containers without NVIDIA tooling. |
| 13 | Packaging, Docker, install/uninstall, diagnostics, final documentation | Clean fresh-host AMD package/container tests, coexistence/install-order/removal tests, license/provenance audit, CUDA package regression, final parity audit. |

Dependencies are sequential where a PR consumes earlier runtime interfaces.
PR2A, PR2B, PR2C, and PR2D are separate worktrees and PRs. PR1's ledger
`depends_on` graph must be acyclic and is checked by CI. Independent work may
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

PR1 pins evaluation datasets, annotations, sample sizes, IoU/confidence
protocols, and NaN/Inf handling. Raw copies are bit-exact for active plane
bytes, pitches, offsets, and metadata. Color conversion has separate rounding
rules with at most 1 LSB per channel. Bilinear resize requires PSNR at least
50 dB, and every pixel, including every edge/ROI pixel, must be within its
documented maximum error rather than relying on an “outlier” exemption.

FP32 tensor outputs use `rtol=1e-4, atol=1e-5`; FP16 uses `rtol=1e-2,
atol=1e-3`. INT8/QDQ adds per-layer scale/zero-point, quantized-kernel, and
dequantized-tensor comparisons against the selected reference. Detector mAP and
recall differ by at most 0.5 percentage points overall and per class, classifier
top-1 by 0.1 point overall and per class, segmentation mIoU by 0.5 point overall
and per class, and tracker MOTA/IDF1/HOTA by 1 point with no more than 2%
additional ID switches. Per-frame/class limits and NaN/Inf classification are
reported. Threshold relaxation requires both reviewers and distributional
evidence.

### Full AMD acceptance pass

Run from a clean checkout and isolated install root:

```bash
GPU_VENDOR=amd ROCM_PATH=/path/to/rocm DS_ROOT=/path/to/amd-root \
  bash build/build.sh --stage-only --package
```

`--stage-only` is a new PR1 mode that installs only beneath `DS_ROOT` and the
package staging directory. It does not run system alternatives, write linker
configuration, clear user caches, or install into system Python. The AMD
launcher sanitizes loader hooks and sets backend-specific `LD_LIBRARY_PATH`,
versioned and unversioned `GST_PLUGIN_PATH[_1_0]`,
`GST_PLUGIN_SYSTEM_PATH[_1_0]`, `GST_REGISTRY[_1_0]`, isolated
`PYTHONPATH`/virtual-environment, and model-repository paths. Separate package
validation explicitly tests the opt-in system-integration path and uninstall.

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
- static compiled-graph inspection and independent untraced ROCm profiling for
  every supported model shape and precision, rejecting prohibited host tensor
  operations and excluding instrumentation-injected transfers;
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
