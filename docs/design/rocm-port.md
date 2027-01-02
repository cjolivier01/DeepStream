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

Parity is reached only when the machine-readable component ledger whose schema
is introduced in this PR, populated during PR0A, and completed in PR1 has an AMD
implementation and passing validation for every portable build
and runtime component. The baseline is generated from tracked targets, optional
and separately built components, tools, every recursive gitlink regardless of
initialization, NVIDIA release contents, exported symbols, dynamically loaded
libraries, GStreamer factories, documented public APIs, samples, and optional
workflows. It also inventories every URL, clone, package, model, dataset,
release asset, and container image with an immutable revision/digest. A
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
- validation host, GPU, ROCm version, commit, test evidence, and model, stream,
  annotation, package, and container-image digests.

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
with an owner and prevents a full-parity declaration. A verified external
restriction such as the sample-asset license uses `blocked-external` with its
evidence and required remedy. It also prevents full parity; an all-achievable
completion report additionally requires every unblocked entry to pass.

The machine-readable contract is [`rocm-parity.schema.json`](rocm-parity.schema.json),
validated by `scripts/validate_rocm_parity.py` before PR0A ledger population.
Both that validator and `scripts/rocm_acceptance.py` support direct
`python3 scripts/<name>.py` invocation from the repository root without
`PYTHONPATH`; their direct-entry bootstrap resolves package imports from the
checkout. The validator has negative fixtures for contradictory status/evidence,
dependencies, assets, manifests, and numerical/performance/stress records.
Version 4 requires typed per-backend evaluation platforms and artifact maps,
physical toolchain identities, successful content-addressed baseline runs, and
component mappings. PR1 independently generates and commits
`docs/design/rocm-baseline.catalog.json` from tracked targets, recursive
gitlinks, physical release members, exported/dynamic symbols, computed and
literal factories, Clang-AST public declarations, samples, workflows, URLs,
container definitions/bases/produced images, immutable dependency locks, and
the reviewed behavior/PR catalog. The generator digest covers the validator and,
conservatively, every `scripts/rocm_*.py` producer/parser module, including OCI,
runtime, loader, binary-evidence, and source-inventory helpers, plus the installed
Requests and HTTPX versions used for URL construction. Clang and its arguments
are pinned by digest; failed or partial parses are not accepted. Multiline public
macros retain their complete original continuation text and source offsets;
comment/directive whitespace and leading block comments are tokenized for
matching, the captured directive `#` supplies the byte offset even when leading
comments contain `#`, and preprocessor source locations select active definitions
from the macro-name line, including identical mutually-exclusive branches.
Unmappable source macros fail with `ParityError`. Bare
Git object mirrors can supply
recursive pinned trees without initialized worktrees, while acceptance worktree
checks remain separate. `FetchContent` and Git-clone repositories require a
physical bare-Git mirror with a content-addressed snapshot, exact commit and
tree IDs, a recursive checkout digest derived from tracked entries, and a
hashed license member at that commit. Each dependency has its own
`gitlink_mirrors` map; every nested declaration must equal the exact gitlink
object in its parent and carries independent checkout, license, and LFS
evidence. Recursive bare-mirror validation inventories every LFS pointer and
requires a sealed physical object whose SHA-256 and size match, with exact
cache coverage and no unused objects. Source inventory uses that sealed object
payload for bare nested mirrors instead of reading a nonexistent worktree file;
missing or tampered payloads fail. Shared references must resolve to the
same identity, and every root/nested mirror and its LFS object map is bound into
the sealed offline cache. Computed downloads,
non-archive media, macro/variable dynamic loads, and computed factory names are
typed inventory entries rather than silently disappearing from coverage. A
runner-executed runtime inventory resolves each computed factory and
configurable load to concrete named records with independent baseline
dispositions; missing or duplicate resolutions fail acceptance.

Full-parity validation requires a clean checkout at `evaluation_commit` and
recomputes the complete independent inventory. Before inventory, physical
verification rejects `skip-worktree`, `assume-unchanged`, other abnormal index
flags, dirty or ignored inputs, HEAD drift, wrong executable/symlink modes,
changed bytes, privilege bits, and LFS size/digest mismatches. Recursive
materialized gitlinks receive the same checks and exact root coverage; bare
mirrors verify the pinned commit and tree at the Git object level and also close
recursively over nested revisions, independent licenses, and physical LFS
objects. Recursion tracking is an active stack: two logical gitlink paths may
share one pinned bare mirror without being misreported as an ancestry cycle.
The populated ledger is detached from the checkout and compared byte-for-byte with
its canonical JSON form. An absolute detached generated-file manifest binds
other generated evidence without a ledger/digest cycle. It must be nonempty and
exactly cover every generated file and symlink beneath declared detached roots,
including executions, JUnit, configuration, raw evidence, packages, and OCI
inputs/outputs. Every absolute file reference in the ledger must be covered;
stale, missing, extra, or checkout-local evidence fails. Generated ledger files
are not hidden by a directory-wide source exclusion. `GENERATED_LEDGER_PATHS`
is excluded only at the root repository; a nested repository's file at the same
relative path remains in both inventory and recursive checkout digest. Driver logs, stage state,
and packages use external paths
from the recorded environment. Every PR record has a unique integration commit
with strict prerequisite ancestry, and the normative prerequisite map is
complete for every planned PR.

Backend-qualified acceptance environments pin `GPU_VENDOR`, absolute and
pairwise-disjoint install/dependency/package/toolchain roots, and physical
compiler, header, and runtime-library identities. Offline cache, executable
allowlist, and failure-shim manifests are content-addressed. Every driver,
build, package, baseline, test, and probe invocation has a runner-issued
invocation and terminal envelope with exact argv, environment, timing, output,
parent execution, and final status; expected-rejection tests and denial shims
must fail, while positive executions must succeed. Every executable resolves
through its recorded `PATH` into the physical host allowlist. Schema-3
invocation/terminal envelopes bind the logical command to sealed memfd images
and actual descriptor-based argv, including every shebang interpreter and the
activity tracer. Independent validation recomputes source and sealed-readback
digests, the shebang chain, launch mappings, and the libseccomp policy, and
checks the terminal process-image and seccomp observations. A descendant-
inherited no-new-privileges filter denies `io_uring_setup`, `io_uring_enter`,
and `io_uring_register` with `EPERM` before every direct or traced exec. One execution
census is completed before source identity and uniqueness checks. Identical
records shared by a run/profiler or archive/conversion loader-cache path are
deduplicated, conflicting duplicate IDs fail, and driver-image loader-cache
executions are included from the start. Platform profiler version executions,
post-profile output captures, and current/baseline memory producer and capture
executions are included with their declared parents from the same first census.

Groups own no source targets, assets, or installed artifacts. A source-less
disposition does not waive the build record for a built implementation;
`no-build` is restricted to artifact-free leaves, with a separate disposition
and test-fixture identity for genuine header/test-only components. Backend-
qualified artifact lists permit different AMD and NVIDIA wheel filenames.
Build outputs match manifested paths and digests for the same backend, root,
source tree, acceptance run, and install digest.

Physical ELF inspection identifies files by magic bytes and derives backend
notes, exported symbols, `DT_NEEDED`, RPATH/RUNPATH, SONAMEs, and flattened
`(consumer, via, needed, resolved)` closure from actual bytes and dependency
objects. Dynamic-load edges additionally require a runner-executed scanner and
exact raw output; their resolved objects join the same reachability closure and
carry caller lineage for inherited RPATH even when reached only by `dlopen`.
First-party DeepStream DSOs require the matching backend note and symbol.
Standalone third-party ELFs use reviewed identity and independent source-lock
provenance without DeepStream notes or symbols. Every resolved physical provider
must match its consumer's ELF class and machine and must be ELF64/x86-64.
Final OCI dependency resolution uses ELF64/x86-64 providers, SONAME-compatible
link chains, loader RPATH/RUNPATH precedence, image environment and cache
entries, and interpreter, audit, and filter edges, all confined to the image
root. `WorkingDir` must be a canonical absolute container path before any
filesystem operation; absolute symlinks resolve from the image root, while
relative links still cannot escape it. OCI `LD_LIBRARY_PATH` accepts both `:`
and `;` separators without changing ELF RPATH/RUNPATH parsing. Every native
member and loader-edge provider is traversed, including disconnected cycles,
with lineage-aware memoization and active-cycle protection. Applicable ancestor
`DT_RPATH` entries propagate through transitive dependencies with each
ancestor's own `$ORIGIN`; `DT_RUNPATH` remains local to its object's direct
dependencies. Conflicting provider selections for one consumer/dependency across
inheritance paths fail. Nonempty `etc/ld.so.preload` is rejected. Cache parsing
is a recorded execution whose SONAME-to-file mappings are validated. AMD images
require `/dev/kfd` and `/dev/dri`, and NVIDIA CUDA/TensorRT/
VPI/NVML/GLVND-driver/`libnvcuvid` dependencies and aliased NVIDIA resolved
paths fail on AMD. NVIDIA workers instead require `/dev/nvidiactl`,
`/dev/nvidia-uvm`, a numbered NVIDIA device, and their validated CUDA closure.
The OCI runner enumerates those host devices itself, records requested and
inspected device identities, and rejects simultaneous AMD/NVIDIA selection.
Wheels are opened as ZIP files: `RECORD`, `METADATA`,
`WHEEL`, PEP 440 versions, ABI/platform tags, dependencies,
RPATHs, and every native ELF member are recomputed. Every native wheel is also
extracted into a declared physical installation root. The extracted files,
types, directories, and digests must exactly match the archive and `RECORD`,
with no additional payload or links. Loader consumers and bundled transitive
dependencies resolve against those extracted physical members while retaining
`wheel:member` logical identities. Import discovery includes native-only
namespace packages even without `top_level.txt`, and loaded native paths must
belong to the manifested wheel. Every transitive pure-Python file and namespace
path must likewise belong to that extraction or an exact digest-reviewed
`system-python` file/tree, including regular files beneath a reviewed tree;
unreviewed modules and NVIDIA package paths fail. Runtime import probes prepend
the current wheel root plus every other independently validated wheel extraction
root, so declared wheel dependencies such as PyYAML can be imported without
coalescing installations. The same validated root union is permitted by the
pure-Python import inventory; every root retains its own exact `RECORD` check.
Install roots and archives are exhaustively
walked, including empty directories and root-confined links; special files and
omissions/additions fail. Every manifest wheel's expanded filename tag set must
exactly equal its declared `WHEEL` tags and is checked against the target host,
even when it is dependency-free or absent from the wheelhouse resolver;
Cartesian-product tag injection fails. Backend local versions are required only for first-party
projects; third-party pure and native wheels retain their valid upstream PEP 440
identity and physical digest.

Each backend has an all-in-one DEB, a split DEB set, and a tarball. Every group
reconciles exactly to the same install manifest. Physical Debian `ar`,
`control.tar.*`, `data.tar.*`, control fields, dependency relationships,
maintainer scripts, payload files, and links are checked independently.
Acyclic `Depends` edges between split sibling packages are retained and checked
for cycles, but sibling relations are excluded from the aggregate comparison
against external replacement dependencies. Package source offers contain the
actual checkout remote, commit, source-tree
digest, payload-closure digest, and legal-manifest digest. A canonical legal
manifest binds every packaged artifact to its source repository/revision,
every root/nested/dependency source tree to independent license and LFS
identities, and every packaged asset to its license and redistribution grant.
Third-party artifacts never default to the root repository: each names an
independently resolved `dependency_locks` entry and exact repository/revision.
Every third-party wheel or standalone artifact also carries digest-bound license,
AMD-use, and redistribution evidence. Both signed grants affirm the permission,
name the artifact URI/revision/digest, and enumerate every native-member digest;
proprietary payloads cannot bypass this requirement through the wheelhouse.
A third-party wheel also binds its wheelhouse URI and physical digest to a
`source_callsite` in `resolved_urls` and to the same source lock. Package
LICENSE, NOTICE, and corresponding-source text is generated from that manifest;
LICENSE includes every packaged asset's digest-verified `license_text`, and
NOTICE includes its verified redistribution terms and conditions in addition to
its identity and grant digests. Arbitrary substituted notices fail. The payload closure includes the
legal manifest, symlinks, empty directories, all Debian relationships, and
maintainer scripts. A digest-verified bare source mirror must contain the
offered commit and tree. Packaged and external assets resolve to physical
payload, license, and grant documents scoped by URI, immutable revision,
content digest, AMD use, redistribution, and reviewer identities. OCI payload
grants must affirm both AMD use and redistribution. Special grants require a substantive
instrument with issuer, recipient, exact asset/revision scope, permitted uses,
redistribution terms, and conditions. Reviewers are an actual list of at least
two distinct, trimmed, nonempty string IDs, and grant `amd_use` and
`redistribution` values must be JSON booleans before any permission comparison.
A detached signature binds the canonical
instrument body to a fingerprint-matched trusted key and issuer. The keyring
contains only that authorized primary key, and GPG runs with `--status-fd` so a
`VALIDSIG` record can be required to name the same signing fingerprint. The
status path and digest are bound into the execution evidence; a multi-key
keyring or successful signature from another key fails. A successful
runner-issued GPG verification execution is required; JSON assertions alone are
insufficient. Dependency replacements carry
immutable revisions and match physical bundled or external dependency objects.


Components are groups or leaves. Groups have nonempty children and derived
summaries only; leaves own behavior/build validation with nonempty behavior
coverage. Behaviors inherit their leaf's `portability` and `applicability`, and
leaf/group status uses one shared reducer with validation precedence
`failed`, `blocked-external`, `unverified`, `passed`. Full parity rejects every
applicable portable leaf that is open, failed, unverified, or
`blocked-external`. A not-applicable exclusion requires matching typed baseline
scope, two distinct reviewers, and passing AMD tests explicitly marked
`negative`. Reviewer-approved NVIDIA-only leaves require scoped rationale,
criterion, reviewer, platform, and passing AMD negative-test IDs and do not
enter the portable pass numerator. Positive implementation tests cannot double
as negative evidence. External blockers require evidence, remedy, and reviewer.

Every pass requires current backend-qualified validation runs, globally unique
run IDs and fully qualified `(component_id, backend, test_id)` test identities,
exact expected-ID coverage, JUnit/artifact/input/result digests,
and counts summing to expected with all selected cases passed. Each run binds
its exact command, platform, install manifest/digest, package digest,
configuration, workload, and backend-conditioned toolchain to the manifest and
evaluation platform. Its physical configuration include graph is parsed by the
pinned canonicalizer, which recomputes raw-file and semantic digests using exact
reviewed AMD/NVIDIA mappings. The runner's invocation and terminal records and
raw stdout/stderr are content-addressed. JUnit counts and outcomes are derived
from actual nonempty `<testcase>` elements, and every test result resolves to
its physical raw output. Each result declares `testcase_ids`; the exact,
nonempty, unique `<testcase id>` (or nonempty `classname:name`) set must equal
that declaration, so a correctly named suite containing unrelated cases fails.
`expected_test_ids` are resolved within that leaf/backend namespace; identical
textual IDs on different backends remain distinct through their fully
qualified identity. Each test names its covered behavior IDs,
owning artifact paths, and `positive`, `negative`, or `informational` evidence
role. Positive
tests exercise an artifact owned by that leaf, or use a reviewed fixture digest
for an artifact-free leaf. Expected-rejection tests identify the rejected
behavior, configuration, and diagnostic. Every required run kind is satisfied
independently for every required backend and behavior in ordinary and
full-parity validation. Any failed or unverified current result associated with
a passed leaf blocks it; supplied performance and stress records are checked
even when optional and are forbidden on mismatched run kinds. Skips,
xfails/xpasses, codegen-only, and missing assets/bindings map to `unverified`
and cannot coexist with a passing outcome.

Numerical behaviors require one typed oracle per validator-required metric and
scope: normalized per-element tensors, operation/format/bit-depth-specific image
comparisons, overall and per-class detector/classifier/segmentation metrics,
and all tracker metrics including ID switches. Tensor evidence uses a
validator-recomputable paired-element normalized aggregate with defined
zero-reference handling, never one unrelated scalar reference value. Tracker
switch evidence carries actual CUDA/AMD counts and computes
`(amd-cuda)/max(1,cuda)`, including the zero-baseline rule and permitted
improvements. PR1's catalog supplies dual-reviewed, content-addressed
specialized codec/audio/other policies. Each metric family uses one joined raw
collection with common dataset/annotation identities, one CUDA run, and one AMD
run. Validators recompute paired tensor/array errors, per-plane pixel error and
PSNR, detector 101-point AP/recall, classifier accuracy, segmentation IoU, and
tracker MOTA/IDF1/HOTA/ID switches from pixels, boxes, labels, masks, and
trajectories. Overall and per-class values, sample counts, and nonfinite
classifications come from the same records; supplied metric scalars are not
evidence. Tracker association uses the pinned IoU protocol and deterministic
frame matching, with trajectory-level IDF1 assignment and detection association
for HOTA. Codec/audio comparators implement named elementwise, exact-sequence,
PSNR, and full-array SSIM algorithms. Specialized comparators cover instance
AP/PQ, ReID Rank-1, OCR CER/WER, optical-flow endpoint error, and
reprojection/trajectory error, including class scopes and valid-vector counts.
A ReID policy requires both Rank-1 and `reid-embedding-v1`; embedding records
share the Rank-1 collection and contain `[gallery-count, dimension]` vectors.
Every error uses a compact canonical JSON `[record-id,gallery-id,axis]` key,
with one distinct scope value per sampled element and independent sample-count
coverage. `per-plane-per-pixel` emits every `record[element-index]` error, never
just per-plane maxima. Detector AP/recall and instance AP/PQ reject every
zero-ground-truth class as undefined instead of manufacturing a zero difference
from equal prediction counts. PSNR/SSIM policies require a minimum quality value; error and difference
policies require an upper bound. Raw collections resolve to canonical physical
JSON files bound to both result digests. Each backend run references a canonical
raw-result artifact and manifest within its evidence root; the manifest binds
the artifact bytes, joined collection digest, backend, and actual output-binding
datatype. A dual-reviewed catalog evaluation manifest pins every record,
frame/sequence, binding and plane identity, shape, datatype, class, and sample
count. Validators reconstruct both artifacts byte-for-byte, require exact
coverage key sets, and independently enforce every overall and per-class
threshold. A classifier class scope with no matching annotations is undefined
and is reported as `ParityError` before metric or coverage evaluation; a
prediction-only class cannot escape as `ZeroDivisionError`.

`error` rejects every nonfinite scalar. `classify` accepts only matching NaN or
matching signed-infinity pairs and reports their counts; mismatched classes or
one-sided nonfinites fail. Structured boxes, scores, and track fields always
require finite values. INT8 and other integer bindings enforce their exact
ranges, while finite FP16/FP32 values must round-trip exactly through their
declared binding datatype. Exact-match PSNR uses the comparator's documented
1,000,000 dB saturation value, with zero pixel error as the exactness check.
Threshold relaxations require two distinct reviewers and distribution evidence,
but do not alter the fixed normalization used to compute the reported error.
Each relaxation resolves a canonical physical document in a content-addressed
registry. It binds the component/behavior, workload, both runs and execution
IDs, raw collection and result artifacts, dataset/annotations, evaluation
manifest, policy, metric/scope/datatype, old and new thresholds, and reviewers.
The validator reconstructs its ordered observations from the raw collection,
recomputes count/min/max/mean/nearest-rank-P95, and requires the distribution to
satisfy the relaxed bound; an unresolved digest or self-authored statistic fails.

Retain per-backend raw configuration digests and separately recomputed semantic
digests. `input_digests` contains only identical portable inputs, including the
catalog-required model source, streams, datasets, and annotations.
`backend_input_digests` separately records engine caches, fixtures, bindings,
containers, and other execution-specific identities without forcing their bytes
to match. Each oracle binds its current AMD run/test and result digest, matching
workload, semantic configuration, semantic inputs, units, datatype, comparator,
and a successful content-addressed CUDA baseline run. Performance and stress
passes use independently pinned workload policies for sample minima,
regression/memory budgets, plateau origin, quiescence, growth, progress
intervals, and final resources. `depends_on` has build/runtime/negative-evidence and backend
semantics. Positive prerequisites require current positive implementation and
test evidence on each consumer backend, recursively through groups; AMD runtime
edges cannot use NVIDIA-only prerequisites. Negative dependencies name nonempty
expected-rejection tests with matching behavior, configuration, and diagnostic.

Every full-parity evaluation platform has a direct host-namespace probe using
absolute tool paths and a sanitized environment. It records `hostname`,
`/etc/machine-id`, the backend GPU/driver query, device UUID, PCI address,
ordinal, architecture, and marketing name. A real HIP or CUDA allocation,
memset, copy-back, and payload verification selects that ordinal and verifies
its PCI address and runtime-library digest. These observed identities must
match the platform declaration and its hardware digest. Every top-level host
observation has an exact Python argv and sanitized environment. Every GPU query
and smoke operation also has a same-PID observation written immediately before
`exec` of the real target; it binds host and machine IDs, UTS/mount namespaces,
PID, target argv, and pre-exec monotonic timestamps. Process and runner
namespaces are compared within each physical host session, never by requiring
one host-local namespace dictionary across different machines. Container or
UTS/mount namespace aliases cannot supply physical host identity.

`acceptance_run.evidence_mode` distinguishes `production` from
`validator-fixture`. Public `--full-parity` validation rejects fixture evidence.
Production full parity requires backend-appropriate activity for every workload:
`rocprofiler-sdk-json-v1` from direct `rocprofv3` on AMD and
`cupti-activity-json-v1` on NVIDIA. Each record binds the selected physical
device, monotonic interval, and result digests. Process identity comes from
process-scoped metadata; every operation separately retains its real worker
`thread_id`. AMD copies require a GPU direction and an observed thread-local
`hipSetDevice`-to-agent correlation, including attach-style profiling; missing
association cannot default to GPU 0. Named and numeric device-to-device forms
validate source and destination agents through their correlated completion;
explicit ordinal pairs, when present, must be complete and select the same
manifested agent. Host-to-host-only activity, missing endpoints, and cross-device
copies fail. Every accepted HIP API record must carry a
successful return status. Async copies and memsets, and synchronous D2D memcpy,
require exactly one matching correlation completion on the selected agent. Every
accepted copy/memset API correlation claim is injective, including synchronous
forms that need no completion: async/sync sharing, duplicate synchronous calls,
and reuse of one completion by multiple API calls fail, while device records
intentionally belonging to one API correlation are retained. Copy/memset API
and completion correlation IDs must be positive integers; ordinals must be nonnegative integers. Canonical
decimal strings are accepted only as `0` or nonzero digits without leading zeroes
and normalize to integers, while booleans, floats, containers, signs, whitespace,
and other spellings fail. `memory_copy` requires
both endpoint IDs: H2D/D2H bind the selected GPU endpoint and require a manifested
host agent at the other, D2D requires both endpoints to select that GPU, and
memset requires its destination on that GPU. `Device` is memset-only; memcpy and
async memcpy require an explicit memcpy direction, including D2D completion
endpoint validation and validation of any explicitly supplied ordinals. `kernel_dispatch` covers
kernel-backed operations. Both forms bind the HIP call's
worker thread and require completed device-side timestamps no earlier than the
call. Present completion statuses accept only supported integer/string success
values; booleans, floats, and other objects fail, as do duplicate, ambiguous,
failed, missing, or incomplete completions.
The CUPTI document contains `format`, `metadata`
(`hostname`, `machine_id`, `pid`, `init_time`, `fini_time`), `devices` (`uuid`,
`architecture`, `marketing_name`, `pci_bdf`), and `records` (`kind`,
`operation`, `process_id`, `thread_id`, `correlation_id`, `start_timestamp`,
`end_timestamp`, and device fields). NVIDIA kernels name `device_uuid`; copies
add `copy_kind` and the relevant `source_device_uuid` and
`destination_device_uuid` values. In single-GPU scope, D2D requires both
endpoint UUIDs to be present and equal to the selected device; missing or
cross-device endpoints fail.

Each platform carries an authenticated `workload_profiler` record containing the
approved `name`, `version`, `format`, executable `path`/`digest`, `producer_kind`,
two distinct `approved_by` reviewers, and a successful `version_execution`. The
same identity, excluding the execution envelope, is pinned in the corresponding
install manifest's `toolchain.workload_profiler`; the existing toolchain digest
therefore covers the approved producer. Production AMD requires producer kind
and tool name `rocprofv3` and direct profiling. Production NVIDIA requires an
explicitly approved `cupti` producer; `validator-fixture` producers are accepted
only in fixture evidence. The version execution invokes exactly
`<profiler.path> --version`, authenticates the same executable path and digest,
and binds its captured stdout. For `rocprofv3`, exactly one `version:` line must
equal the approved version. Other producers emit exactly `<name> <version>\n`.
The activity references this platform version execution by ID rather than
substituting its own tool declaration.

After the profiler terminates, the runner executes
`/usr/bin/sha256sum -- <activity.path>` as a successful child of the profiler
execution. This post-profile capture starts no earlier than the profiler
terminal record; it need not run while a separately attached profiler or the
workload remains alive. Its argv and exact `<hex>  <path>\n` stdout are checked,
and that digest must equal both `activity.digest` and the digest of the current
raw activity file. The raw file must have been written during the authenticated
profiler interval, and the capture terminal must predate the populated ledger.
Missing captures, arbitrary JSON-writing substitutes,
changed paths, stale output, and post-capture mutations fail. The capture joins
execution ancestry, source identity, allowlist, and census checks. Runner
helpers for these version, profile, and capture executions live in
`scripts/rocm_profiler.py`.

The profiler's semantic target must equal `workload_argv` and the workload
command. Direct AMD and direct CUPTI profiling prepare a sealed workload image
and separately authenticate the wrapped workload's exec-time PID/start ticks,
actual argv, and executable device/inode/digest. A mandatory runner-issued
`workload_process_observation_execution` reads the authenticated target's live
`/proc/<pid>/status` PPid and start ticks and requires its
`/proc/<pid>/cmdline` to equal `workload_execution_image.actual_argv`, which is
distinct from logical `workload_argv` for sealed scripts and descriptors. The
observer captures argv, executable identity, and ancestry while the target is
live, then polls the same PID/start-tick generation through target exit before
reading the profiler metadata. Its `observed_monotonic_ns` and
`exit_observed_monotonic_ns` must establish a live interval inside the
observation execution; `on_complete` JSON, missing executions or start ticks,
stale generations, substituted executable identities, and post-exit fabrication
fail. Direct CUPTI's observed parent/ancestor chain must contain the separately
authenticated root profiler PID. Direct AMD ancestry uses the observed live
chain, including a real PPid of 1 after reparenting, rather than assigning the
attached tracer or profiler as the parent. Direct profiling on a host uses the
logical argv following `--`; attach-style profiling uses the exact traced PID
and runner-observed ancestry. Host attach-style profiling uses the same
mandatory observation-execution and start-tick contract. Its `/proc` monitor
captures real ancestry, argv, process start and exit, starts before worker exit,
and binds the worker terminal lifetime. Both initial and zombie-polling
`/proc/<pid>/stat` parses split after the final closing parenthesis, so process
names containing spaces preserve the state field. Attach observations accept
the runner itself and direct or multi-level descendants. They record the actual
immediate `parent_process_id` and order `ancestor_process_ids` as
`[immediate parent, ..., runner]`. OCI workloads use a host-executed
attach-style profiler bound to the daemon-inspected container `State.Pid`,
rather than treating the `docker run` client PID as the workload parent. The
inspection snapshot records that PID's start ticks and argv. Every OCI attach
observation starts after inspection and before profiling, authenticates the
inspection digest and container ID, reads real `/proc` start ticks, argv, and
ancestry, publishes initial-capture readiness, rejects PID reuse while polling
for exit, and waits for the worker terminal before emitting its observation.
The validator binds the observation's parent, source, environment, result,
output, freshness, and execution census, and requires its start-tick/argv
identity to match the independent inspection snapshot. A digest-bound
`workload_process_observation` is required with `execution_id`, `process_id`,
`process_start_ticks`, `parent_process_id` (or the full
`ancestor_process_ids` chain), `argv`, `host`, `host_id`, `observation_kind`,
`observed_monotonic_ns`, `exit_observed_monotonic_ns`, `started_monotonic_ns`,
`ended_monotonic_ns`, and `result_digest`. OCI observations additionally carry
`container_id`. The inline process record must equal that physical observation.
This is the runtime
producer interface required for every positive AMD and NVIDIA workload; a
separate platform smoke operation or unrelated concurrent profiler cannot
prove workload GPU usage. Validator fixtures exercise the schema and negative
gates and cannot substantiate a production parity claim. In particular, the
fixtures do not demonstrate that `rocprofv3` attach works in a container;
production AMD workload evidence uses direct `rocprofv3` profiling. Deterministic
CUPTI-format fixtures exercise process/lifecycle validation only and do not
claim real `rocprofv3 --pid` or CUPTI container attach.

`evaluation_platforms` permits multiple AMD hosts. ROCm UCX/RDMA behaviors
require an ordered pair of AMD endpoint platform IDs, distinct physical host
IDs and hostnames, per-endpoint GPU and RDMA-interface identities, and passing
registered-HIP-memory plus bidirectional ordering evidence. Pinned tests cover
HIP registration on both endpoints, each transfer direction, and ordered
submission/completion/data/close acknowledgements. Content-addressed raw records
bind registered allocation IDs, transfer IDs and byte counts, interfaces,
sequences, both endpoint IDs, the exact test execution, and its result digest;
the ordered primary endpoint's execution record must be identical to the test
execution record, so a secondary or substituted primary cannot satisfy them. An unrelated integration test cannot satisfy them. Each endpoint execution
also binds a direct host observation containing host and machine IDs, GPU probe
output, RDMA interface and device observations, wrapper PID, timing, and actual
stdout/stderr digests. The actual RDMA command and each GPU query have their
own same-PID pre-`exec` host/machine/PID/argv observations and runner-issued
execution envelopes. On each endpoint's physical host, the actual command and
queries must finish before result observation starts; monotonic timestamps are
never compared across different hosts. Production requires a real interface
index and RDMA device presence, and the raw registrations and transfers must
equal the parsed result emitted by those commands. A single platform record
cannot satisfy a two-host requirement. A container hostname or another alias on the same observed machine
cannot represent a second host; without two physical AMD endpoints, the
two-host entries remain unverified and full parity fails. Install manifests use
`device_config_digest` for host-independent GPU/OS/driver identity, while runs
and performance baselines additionally retain full `hardware_config_digest`
host identity. Identical install bytes can therefore be verified on both AMD
hosts without weakening fixed-host performance comparisons.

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
- The bundled `LicenseAgreement.pdf`, DeepStream Supplement §3II, restricts the
  SDK to a computer system with NVIDIA GPU hardware and NVIDIA drivers. Under
  the current terms, AMD builds cannot use or redistribute either
  `deepstream-binaries-*` or `deepstream-sample-data_*`; source4's exact models
  and streams cannot be AMD acceptance assets without separate permission or
  equivalently licensed originals.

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
| Release assets | Under the bundled supplement, AMD builds exclude all NVIDIA release binary and sample-data assets. Use repository sources under their stated open licenses and separately licensed/open assets. A later written NVIDIA grant can change an asset's ledger status. PR1 records an AMD replacement or justified vendor-specific disposition for every artifact and symbol before scheduling consumers. |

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
Generated protobuf sources, copied headers, and link stubs live only under
backend/dependency-fingerprinted build directories, keyed on proto inputs,
generator binary/dependency digests, backend, and generation options. Include
order selects that directory. Alternating CUDA/AMD builds use deliberately
different generator versions and stub ABIs to prove no stale source-directory
artifact is reused.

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
identity. `hipPointerGetAttributes` is used only for type/device validation.
Foreign allocations used by retained asynchronous operations require explicit
registration with base, extent, device, identity, and retain/release callbacks;
unregistered pointers are limited to synchronous calls with a documented caller
lifetime. Test interior pointers, invalid extents, early frees, and address
reuse. Registry locking and interval-lookup overhead are measured.

Each borrowed view has a control block owning a deep copy of its selected
`NvBufSurfaceParams[]`, independent mapping state, and references to every frame
backing and parent `GstBuffer`. Supported secondary objects are retained;
unsupported ones reject view creation. Registered owning views are mandatory
for retained/asynchronous use. Raw legacy copies are ephemeral only: callers
retain the parent and secondary objects, and async submission snapshots all
descriptor state. Legacy views must share one device and memory type;
heterogeneous views require a per-frame V2 API or are rejected. Contiguity is
recomputed from actual ranges. Parent and sibling map/unmap operations cannot
overwrite each other's state. Tests cover synthetic, sliced, mixed-source, and
concurrent-mapping views plus retention beyond upstream release.

Async operations create shared reference-counted operation nodes with
`reserved → submitted → completed`, `reserved → failed|cancelled`, and
`submitted → draining → failed|cancelled` states, exactly one terminal
transition, and consumer leases against every input/output backing. `submitted`
is the pending state; waiting alone never changes it. Cancellation or failure
from `submitted` enters `draining` with that reason and never bypasses device
completion. Successful completion is legal only when it linearizes before
cancellation/failure is accepted; once either reason is recorded, `completed`
and output publication are prohibited and RAW descendants receive terminal
failure. `reserved → submitted` is the admission linearization point at the
first command; only failure/cancellation before that command guarantees no
work. Every post-admission command-submission failure, cancellation, or GPU
failure enters `draining`; successful commands leave the operation `submitted`
until successful completion linearizes. Output publication, dependency
relinking, callbacks, lease release,
and terminal status become visible only after all submitted device and external
accesses drain. Device loss quarantines affected allocations until all external
mappings are destroyed and a defined reset/reinitialization recovery completes;
a failed wait never authorizes pool reuse. Dependency edges record read/write
access. Hazard-chain insertion, command submission, cancellation, and `sync_obj`
publication are linearized under the submission lock; successors retain
predecessor nodes. Blocking drains occur after releasing that lock, and
completion callbacks execute outside it. For a non-null out-parameter,
initialize `*sync_obj = NULL`. Pre-admission failure/cancellation submits no
work, returns an error with a null handle, and releases leases exactly once.
After the first command, return success with a valid waitable handle or drain
and return an error with the handle still null, as required by existing
error-path callers.

Cancellation/failure of a writer propagates terminal failure to every
read-after-write dependent and prevents output publication. Relinking is allowed
only for dependencies whose semantics remain valid without the cancelled
operation and only after its drain; already-submitted descendants use
drain-and-fail handling and return terminal status through every affected sync
object.

Per-backing reader/writer hazard state and atomic lease/generation transitions
order GPU reads after the current writer and writes after all readers/writers.
CPU reads drain writers, CPU writes drain all accesses, and destruction drains
or defers every access; `NvBufSurfaceSyncForCpu` and `SyncForDevice` apply the
same rules. V1 `SyncForCpu` atomically acquires a read or write lease from the
mapping mode after draining conflicting accesses. Read leases remain until
`NvBufSurfaceUnMap`; write leases remain until `SyncForDevice` or unmap.
`SyncForDevice` publishes the CPU-write hazard before releasing, and unmap
without that call conservatively publishes a write hazard for read/write
mappings. Persistent mappings use bounded scoped intervals or conservatively
retain the backing and block conflicting reuse. V2 scoped CPU read/write leases
cover actual access intervals separately from persistent mapping lifetime, and
internal users migrate to bounded acquire/release regions. Pool reuse drains all
HIP/VA/GL/peer leases.

PR2A–PR6 inventory every direct `dataPtr` read/write and wrap it in the same
hazard graph, including OSD's private nonblocking stream, `gst-dsexample-cuda`,
`nvbufsurfacewrite`, custom inference converters, and the IPC super-resolution
template. Each raw access acquires a read/write lease, waits for conflicting
hazards on the accessing stream, publishes a successor hazard, and retains the
base allocation and parent through completion. A synchronous legacy adapter
drains before and after access and updates the hazard state before releasing.
Asynchronous `Buffer_Async` writers deep-COW before queuing and hold V2 leases
through downstream completion; overwriting a reused input allocation without
this ordering is a test failure. Registered base/extent tracking, rather than
an interior `dataPtr`, determines identity. Test each inventoried caller with
delayed writers, VA/GL consumers, COW, and immediate pool reuse.

Submission is transactional: failure before the first command releases leases;
after submission, the call returns a valid completion handle or drains submitted
work before returning an error. Parameters, backings, and stream state remain
retained through that drain, with fault injection at every post-submission
failure point. A null transform `sync_obj` blocks before return. Legacy V1 wait
APIs preserve blocking/draining behavior and their existing error enum; V2 adds
an explicit pending/timeout result. PR2C inventories every asynchronous
transform/composite caller and post-admission continuation, including mux,
tiler, nvinfer, nvinferserver batch/preprocess, nvdspreprocess, and Unix-FD
export. Every caller enqueues only successful submissions, makes waits
status-returning, checks the second tiler scratch→output submission, and
retains/retries or propagates pending work without destroying its handle or
unreffing live inputs. Wait or continuation failure suppresses conversion,
inference, metadata attachment, IPC export, and buffer publication, with exact
rollback for converted buffers, parent references, and mux metadata-copy
failure after admission. Tiler scales object/display metadata and computes the
next canvas cache in private staged state. Commit input/cache changes,
construct output metadata, and publish only after both submissions and all
waits succeed; otherwise discard staged state or restore snapshots, with
source/cache immutability assertions at every injected failure. Null-safe
destruction and every continuation are fault-injected. A V2
timed wait that times out leaves the operation pending, the object waitable,
and every lease retained; destruction while pending drains or detaches with
completion-deferred release. Callers propagate errors instead of
releasing/pushing buffers unconditionally. Operations requiring co-located
inputs reject mixed devices; supported cross-device copies and P2P use both
contexts, ordered events on both devices, and leases on both allocations.

A versioned `DsGpuExternalSurfaceDesc` carries structure size/version, backend,
width/height, neutral color format, scan format, per-plane second-field offsets,
explicit field order/layout with extent validation for both fields, chroma
subsampling and colorimetry, stable source-device identity, DRM format, object
FDs/modifiers, per-plane object indices, pitches, offsets, sizes, and
synchronization FDs. Interlaced descriptors and caps without complete field
metadata are rejected and leave that parity entry open. A
validated VA descriptor plus negotiated CAPS/colorimetry is an alternative
mandatory input bundle; incomplete metadata rejects projection. Session
negotiation maps stable source identity to the receiver's local HIP ordinal and
rejects mismatches initially unless an explicit cross-device path supplies both
contexts, events, and leases.

New accessor APIs preserve all existing enum values and public structure
layouts. Imported linear surfaces report the neutral GPU-device alias of
`NVBUF_MEM_CUDA_DEVICE` with `dataPtr` and plane fields valid; Jetson-only types
fail. The FD stays in the descriptor rather than making `bufferDesc` valid in a
CUDA_DEVICE branch. Multi-object/tiled layouts use canonical-pool conversion;
legacy one-FD `NvBufSurfaceMapParams` never describes multi-object VA surfaces.

Descriptor version 1 defines every object FD's ownership on entry, successful
import, cache hit, each partial-failure stage, and teardown: accessors
explicitly duplicate or consume them, and all remaining FDs stay caller-owned.
Later-version close/duplicate wording applies only to synchronization/fence
FDs.

`drm-format` caps are allocator preferences, not layout proof. Validate every
acquired buffer's `VADRMPRIMESurfaceDescriptor`: `num_objects == 1`, every plane
`object_index == 0`, layer/plane counts, modifier, pitch, offsets, and extents
within the object. Same-caps multi-object buffers take the staging path and have
a dedicated negative test.

External descriptor version 1 carries zero synchronization FDs and requires
producer completion before import. Nonzero fences are rejected until a typed,
validated acquire path exists. Later versions define direction, access mode,
generation/timeline, and close/duplicate ownership for every FD.

`NvBufSurfTransform` operations accept a HIP stream through the neutral session
API. Before every HIP-to-VA submission, create an event with
`hipEventCreateWithFlags(&event, hipEventReleaseToSystem)`, record it with
`hipEventRecord` or `hipEventRecordWithFlags(..., hipEventRecordDefault)`, and
wait with `hipEventSynchronize`, checking every status; use
`hipStreamSynchronize` as the baseline. On the selected HIP 7.19.26503 runtime,
a direct gfx1200 probe returned success for create-with-system-release and
`hipErrorInvalidValue` for record-with-system-release; PR0A repeats that exact
probe for each pinned runtime rather than relying on contradictory header
comments. The build places the selected `ROCM_PATH/include` ahead of stale
system HIP headers (using the compiler's effective system-include ordering),
verifies the resolved header/library versions, and fails on any mismatch.
Define a validated GL acquire path with the same synchronized fallback. Event recording
alone is incomplete. `hipEventReleaseToDevice` and
`hipEventDisableSystemFence` are forbidden; `hipStreamWaitEvent` alone is
insufficient. Each new VA-produced generation calls `vaSyncSurface` before HIP
reads. Test alternating VA/HIP writers through VA readback and display.

Separate raw encode-source leases from reconstructed/reference-picture leases.
Retain each raw source until its own output retrieval or `vaSyncSurface(source)`
completes. Independently retain every installed `CurrPic`, reconstructed, and
valid H.264/H.265/AV1 reference surface from DPB installation until DPB eviction
and completion of every submitted picture that could reference it, including
future AV1 references. Drain remaining references at EOS, renegotiation, and
teardown. Decoder DPB surfaces likewise remain in the codec-owned pool until
codec release plus downstream leases drain; no decoded callback alone transfers
ownership to a recyclable canonical slot. Add H.264/H.265 P/B GOP and AV1
future-reference pool-reuse tests.

GL leases use baseline `glFinish()` or a validated GL/EGL fence path described
below. `GstGLSyncMeta.free_gl` only releases callback data and is not scanout
completion. Windowed presentation
retains each surface until the window-system release signal, such as
`wl_buffer.release`, covering the presented generation; where no presentation
release exists, retain conservatively or copy into renderer-owned storage.
`glFinish` orders GL work but does not establish compositor scanout release.
Test delayed release and alternating HIP writes before pool reuse. GL-to-HIP
access uses `hipGraphicsMapResources`/`hipGraphicsUnmapResources` only for
validated GLX-capable interop, with registration retained through mapped work.
Surfaceless EGL uses the DMA-BUF external-memory import route instead of
`hipGraphics*`. Incoming `GstGLSyncMeta` uses a status-returning
GL-context-thread adapter for its sync object, accepting only
`GL_ALREADY_SIGNALED` or `GL_CONDITION_SATISFIED`; the void
`gst_gl_sync_meta_wait_cpu()` helper cannot report failure and may retry
indefinitely. Foreign sync-meta implementations require an equivalent checked
callback or a validated conservative fallback. Timeout/`GL_WAIT_FAILED`
retains leases and rejects acquisition. GL acquisition uses
producing-context `glFinish`, or `glFenceSync` plus `glFlush` (or
`GL_SYNC_FLUSH_COMMANDS_BIT` on the first same-context wait), then
`glClientWaitSync` returning only `ALREADY_SIGNALED` or `CONDITION_SATISFIED`.
The separate EGL path uses `eglCreateSyncKHR(EGL_SYNC_FENCE_KHR)` and
`eglClientWaitSyncKHR` with `EGL_SYNC_FLUSH_COMMANDS_BIT_KHR`, accepts only
`EGL_CONDITION_SATISFIED`, and destroys the sync after the wait. EGL and GL sync
objects are never interchanged. Timeout/`WAIT_FAILED` retains leases and rejects
acquisition. HIP completion is required before GL reuse. PR0A rejects
unsupported interop rather than selecting it implicitly.

PR2B and PR2C include an explicit table for every `NvBufSurfaceMemType`, all public
surface/transform entry points, thread-local session behavior, and the format ×
operation × filter matrix. `NVBUF_MEM_DEFAULT` maps to GPU device memory on AMD;
Jetson-only types return the documented unsupported error. Interpolation
`Algo1–3` receives measured HIP implementations. `Algo4` reproduces the recorded
NVIDIA dGPU ignore/fallback/error behavior and its pixels; an unsupported
portable algorithm remains an open parity entry rather than a passing rejection.

A conformance harness first records the NVIDIA implementation's pitch/alignment,
chroma siting, color matrix/range, ROI rounding, mapping, copy, transform, and
composite behavior on an NVIDIA host. AMD results use the same vectors and
tolerances. Shared-code PRs cannot merge with the NVIDIA conformance job
unverified.

### 4.3 Zero-copy interoperability gate

The canonical AMD video-frame pool owns VA/DRM-allocated, linear, single-object
surfaces. Each pool buffer is imported into HIP once and cached. VA VPP/GPU
staging is the functional **zero-host-copy** baseline. PR3's zero-copy gate
additionally requires direct decode into the canonical VA pool or validated
import of the decoder's actual output allocation; otherwise zero-copy parity
stays unresolved. The encoder consumes the pool's VA surface, so no
HIP-allocation-to-DMA-BUF export API is required.

Before codec and pipeline parity is claimed, PR0A must complete this spike:

1. Match the HIP device and VA render node by PCI BDF and allocate the canonical
   pool with a linear DRM modifier.
2. Decode H.264 and transfer the decoded frame into the canonical pool. Test
   direct import separately to establish whether it is a valid optimization.
3. Call `vaSyncSurface` before HIP reads. Export with
   `mem_type = VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2` and
   `VA_EXPORT_SURFACE_READ_WRITE | VA_EXPORT_SURFACE_COMPOSED_LAYERS` as the
   baseline, validating returned layer/plane counts against format; support
   `SEPARATE_LAYERS` only as a separately validated alternative. Use
   `hipExternalMemoryHandleTypeOpaqueFd`, import/map the complete object, and
   derive planes from the VA descriptor. Keep every exported FD open until
   every required complete-object/view mapping call succeeds; HIP import
   constructs an external-buffer object before later mapping uses that stored
   FD. Close each FD exactly once after all mappings succeed and on every
   failure path without double-closing. Test close-before-map and FD-reuse
   regressions. VMM/DMA-BUF variants are separate probes.
   Obtain the actual DMA-BUF object size with `lseek`, reject short or
   inconsistent objects, and use checked 64-bit arithmetic for VA's 32-bit
   object size plus every plane extent. Key import caches by backing identity
   and importing HIP device/context. Use save/set/restore device guards around
   import, map, free, external-memory destruction, events, and GL interop;
   never let a default device-0 lookup select another device's mapping.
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
reuse waits for all consumers, including decoder-picture-buffer references held
by the codec. If a decode API offers no way to retain a frame beyond its callback,
zero-copy requires an in-flight copy and is classified zero-host-copy. EOS drains
or preserves outstanding transfers until their acknowledgements complete before
element teardown. PR0A also covers multi-stream operation, P010, resolution
changes, pool exhaustion, writable-copy-on-write handling for in-place OSD,
teardown under load, and a 10,000-iteration import/release leak loop.

“Zero-copy” means the same backing allocation identity from producer through
consumer. Every VPP/GPU transfer is **zero-host-copy**, with device-copy counts
and bytes, and does not pass the zero-copy entry. Host staging is a third state
and passes neither. Record identity at decoder output, HIP import, transform
input, and encoder input. These states are reported through
element properties, statistics, and bus messages rather than pad caps.

### 4.4 Cross-process and RDMA transport

Replace native-structure serialization and single-FD caches with a versioned
wire contract containing backend, allocation identity/generation, descriptor
version, format/modifiers, plane layout, second-field offsets and field order,
batch composition, memory count/type,
per-memory sizes/offsets, buffer offsets, timestamps/duration and timestamp-mode
conversion, flags, chroma/colorimetry, SEI and ancillary metadata, object FDs,
and fence records. Define ordered HELLO/CAPS/NEW_BUFFER/ACK/EOS plus
source-scoped PAD_ADDED, PAD_DELETED, STREAM_EOS, STREAM_RESET, STREAM_SEGMENT,
and STREAM_START messages, ordered against buffers and renegotiation. Encode
source ID, stream ID, and every segment/rate/base field explicitly rather than
native `GstSegment`, with reordering, reset, reconnect, and timestamp tests.
Define version/feature/device negotiation. HELLO/CAPS negotiates a named, versioned
DeepStream metadata codec and every NEW_BUFFER identifies its codec and payload
length. Reject required unrepresentable metadata or keep that parity entry open,
with a no-serializer test and reconstructed frame/object relationship checks.
Define a versioned payload-kind union for every advertised UCX kind: video
surfaces, `NvBufAudio`, raw audio, and text, with explicit layouts rather than
native-structure casts. Ordinary `GstMeta` uses typed envelopes containing API,
codec/version, flags, length, and repeated-instance semantics, including
`GstReferenceTimestampMeta`; unsupported required metas reject before transfer.
Negotiate network clock domains explicitly. Preserve running time for two-host
UCX, and permit monotonic rebasing only for a verified shared clock domain or a
measured offset protocol with uncertainty bounds. Test mixed payloads,
duplicate metas, timestamp domains, and unsupported-meta rejection.

Each UCX worker has one serialized I/O/progress context covering send, receive,
flush, callbacks, and `ucp_worker_progress`; `UCS_THREAD_MODE_SINGLE` never
shares a worker concurrently across batch tasks. A connection-wide submission
sequence gates receiver publication of CAPS/events/buffers regardless of
endpoint, preventing endpoint-zero events from overtaking data elsewhere.
Test `batchSize > ep_num`, concurrent metadata, renegotiation, and teardown.
EOS never acknowledges outstanding transfers. HIP IPC handles are
backend-tagged and never placed in a CUDA IPC field.

The selected HIP external-semaphore API is unsupported on Linux, so the initial
protocol is synchronous at the sender boundary. Drain every producer using its
own mechanism before export, including `vaSyncSurface` for VA generations and a
system-scope HIP wait for HIP generations. Every send and acknowledgement has a
connection/session epoch, unique `transfer_id`, and allocation generation. Track
one sender lease per transfer and acknowledge data completion only after every
consumer GPU/external lease drains; duplicate acknowledgements are invalid.
Separate that data lease from mapping destruction. Require a generation/session
`CLOSE_ACK` only after successful `hipIpcCloseMemHandle`, because `hipFree`
before the importer closes its mapping is undefined. Gate exporter `hipFree`
and pool reuse on that close acknowledgement or proven peer-process/GPU
teardown, even when data completion arrived while a mapping remained cached.
Reuse an allocation only after a valid generation-bound CLOSE_ACK or a
validated consumer release fence covering every external access and mapping. On unrecoverable disconnect,
first drain local device work, then mark transport-affected operations failed,
wake waiters, and fail dependents without publishing output. Separate this
terminal failure settlement from reuse authorization: retire the allocation
from the sender's reusable pool and keep it generation-quarantined until a
valid consumer fence or proven peer/GPU teardown makes every external access
impossible. Peer death or dropping local handles alone never authorizes reuse.
Apply a quarantine memory/FD budget with backpressure or allocation failure
when exhausted; repeated reconnects must not grow retained state without
bound. Repeated reconnect tests prove bounded memory/FD retention.

A fence record has kind, explicit `acquire|release` role, allocation/object/
batch scope and FD index, access mode, generation, timeline point where
applicable, waiting side and ioctl/import mode, ACK gating, and close ownership;
FDs use `SCM_RIGHTS`/`GUnixFDList`. Typed sync-file/DRM-syncobj fences are
enabled only after two-process demonstrations of every transition;
`DMA_BUF_IOCTL_EXPORT_SYNC_FILE` is not a HIP-event converter.

Validate truncation, length/count overflow, FD count, metadata preservation,
reordering, disconnect during frames, FD reuse, and peer rejection in two-process
tests. ROCm-enabled UCX is separate from CUDA-enabled UCX. Query
`UCP_ATTR_FIELD_MEMORY_TYPES`, set `UCP_OP_ATTR_FIELD_MEMORY_TYPE` and
the allocation-derived memory type on every applicable request: ROCm device,
ROCm-managed, or host, querying support for each selected type and retaining
each registered allocation/memory handle through its operation. Unsupported
types use the explicit host-copy path or reject RDMA. Release HIP writes at
system scope before sending and retain sources through send completion. For
AM-RNDV, wait for `ucp_am_recv_data_nbx` completion, then select the owning
device and query `hipDeviceAttributeGPUDirectRDMASupported`,
`hipDeviceAttributeGPUDirectRDMAWritesOrdering`, and
`hipDeviceAttributeGPUDirectRDMAFlushWritesOptions`. When hardware ordering is
insufficient, require and check
`hipDeviceFlushGPUDirectRDMAWrites(hipFlushGPUDirectRDMAWritesTargetCurrentDevice,
hipFlushGPUDirectRDMAWritesToOwner)` before submitting HIP readers, or the
`...ToAllDevices` scope for peer consumption. This host-ordered inbound
visibility barrier does not synchronize a stream; retain leases and suppress
publication on every failure. `hipStreamMemOpFlushRemoteWrites` is unsupported
on the pinned runtime, and `ucp_worker_flush_nbx` is reserved for explicit
RMA/AMO, not AM-RNDV receive visibility. Separately order outbound HIP writes
before NIC reads. GPU RDMA requires two-host registered-HIP-memory and
bidirectional ordering tests. System-memory transport can provide functional messaging with
explicit copies but passes neither zero-copy nor RDMA entries.

### 4.5 GStreamer memory contract

AMD retains `video/x-raw(memory:NVMM)` and the existing mapped
`NvBufSurface`-in-`GstMemory` representation so vendor-neutral elements require
no parallel buffer API. PR2B reimplements the binary `libnvdsbufferpool` allocator
and pool, including `GstNvDsBufferPool`, the `nvds` allocator,
`GstBufferPoolOptionNvDsMeta`, pool configuration keys, and the `NV_BUF` qdata
magic. The separate source-built `libnvdsgst_bufferpool` remains a distinct API.
The bridge and adapters forward/answer `nv-batch-size` and
`num-surfaces-per-buffers`, configure matching `NvBufSurface.batchSize`/
`surfaceList`, and preserve exact `nvbuf-memory-type`, `num-surfaces-per-frame`,
and `gpu-id` caps fields through renegotiation. PR2B publishes the complete
query table with direction and defaults, including `nv-resolution`,
`nv-sourceid`, `nv-stream-caps`, `nv-nppstream`, and allocation/drifting-timestamp
queries. A versioned backend-tagged neutral stream query replaces serialization
of a raw CUDA stream as `G_TYPE_UINT64`; legacy CUDA queries retain their
behavior only on CUDA. Enforce mux batch divisibility and matching `batchSize`,
`numFilled`, `surfaceList` count, frame `batch_id`, and source identity through
bridge, demux, COW, and IPC, with negative tests for inconsistent views. Test
values greater than one through allocation, demux, COW, and IPC with unmodified
consumers.

A VA/DMABuf-to-NVMM bridge holds a reference to the parent `GstBuffer` and its
canonical VA/DRM pool allocation until every NVMM view and GPU consumer is
released. It constrains `drm-format` to the negotiated linear single-object
layout and invalidates imports on renegotiation. Mapping, timestamps, and GstMeta
ownership follow the existing pool contract. Writability is decided from private
backing identity and exclusive leases. OSD uses normal
`transform`/`prepare_output_buffer` processing so privately shared but
GStreamer-writable views cannot bypass the check. Return input only when
`gst_buffer_is_writable()`, `gst_buffer_is_all_memory_writable()`, and private
backing are exclusive; force deep COW for every read-only memory view. Every
pixel-writing configuration also sets `gst_base_transform_set_in_place(FALSE)`,
`gst_base_transform_set_passthrough(FALSE)`, and
`passthrough_on_same_caps = FALSE`, with invocation tests proving a distinct
`outbuf`. Otherwise use the common deep-COW helper for every in-place pixel
writer, explicitly including
`dsexample` blur and `gst-dsexample-cuda`. Every pixel-writing example
implements `prepare_output_buffer` plus `transform`, returns the COW buffer
through `outbuf`, and disables in-place processing for pixel-writing
configurations. CPU `dsexample` blur uses a HIP implementation or explicit
pinned/unified staging with scoped CPU read/write leases, copyback ordering,
and host-copy reporting; that route does not require device-only canonical
mapping. The helper starts from the new canonical allocation's descriptors, copies every
GPU plane, and preserves buffer flags, timestamps, applicable `GstMeta`, and the
complete `NvDsBatchMeta` frame/object/classifier/label/user-metadata graph with
correct parent relationships. Use a copy context mapping every source batch,
frame, object, ROI, and user-meta node to its destination. Rebind every
`NvDsRoiMeta.frame_meta` and `object_meta`, retain the actual converted-pool
`GstBuffer` for `converted_buffer` rather than substituting the canonical COW
surface, and handle standalone/object-level ROI metadata. Pass the enclosing
`NvDsUserMeta*` to nested copy callbacks as their contracts require. Hold the
recursive batch `meta_mutex` continuously through preflight and immutable
destination construction, serialize transport metadata into transport-owned
storage, and roll back partial results on failure. Install destination
`dataPtr`/DMA-BUF identity, initialize independent mapping state,
retain/recreate secondary objects by ownership, and rebuild destination-owned
`NV_BUF` qdata. Preflight every user metadata copy callback before mutation:
noncopyable entries require an owning deep-copy/shared-lease representation,
never the existing silent skip. `NVDS_PREPROCESS_BATCH_META` requires an owning
copy retaining its tensor/ROI association and converted-buffer lease, or the
preprocess→COW→tensor-from-meta configuration rejects before processing; add
that lifetime test and run inference after source-buffer destruction through
both nvinfer and nvinferserver. Mark NVMM
memory `NO_SHARE`; ordinary `gst_buffer_make_writable()` is insufficient. Plane
copies complete before the helper returns, or every access path consumes a
mandatory destination-ready event. Require distinct DMA-BUF identities and
unchanged source pixels.

Writer-mode properties such as `blur-objects` and `full-frame` freeze after
`start()`, or their setters and buffer processing share a configuration lock
that applies flags, in-place/passthrough mode, and pixel-writer routing
atomically after draining the previous mode. No streaming-time transition can
enter an unprotected writer. Test false→true and true→false transitions on
shared canonical backings, including the CUDA example's AMD replacement.

PR2B enumerates every pad template and validates caps negotiation with an
unmodified, genuinely vendor-neutral NVMM consumer fixture in an AMD pipeline.
The separately ported `dsexample` is tested in PR6 as an AMD integration workload,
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
declarations and `NvDsInferInitializeInputLayers`, and include it from the
legacy `nvdsinfer_custom_impl.h`. Invoke that initializer exactly once per
public context, retain its host storage through device upload, and replicate
initialized values to every independent lane. Build a stock multi-input custom
library without TensorRT and verify values on every lane. Guard the
TensorRT-only declarations for CUDA builds. Split DBSCAN utilities from TensorRT
model builders, TLT decoding, preprocessing CUDA/NVTX declarations, and engine
creation. PR1 records a per-header disposition for every CUDA/TensorRT-typed
public header, including mask, OSD, OBB, Warp360, logger, preprocessing, and DS3D
interfaces. Existing include paths continue to work for CUDA consumers.

Versioned queue-input descriptors carry producer stream/event, device,
registered base/extent, and retain/release ownership for every raw and
preprocessed tensor. The V1 adapter uses a verifiable session stream and return
callback or synchronously copies into context-owned storage; inputs that can
satisfy neither are rejected. Atomic sequenced FIFO insertion under
lifecycle/submission synchronization, before the first GPU command or callback
publication, is the admission linearization point; queue return only reports the
established result. Admission transfers ownership and guarantees exactly one
callback and one dequeue outcome. Every error return means no admission, no
callback, and unchanged caller ownership. Output slots, FIFO records, events,
and callback state are allocated before insertion; post-admission failures
produce success with a terminal failed record. Stock element callers gain an
explicit pre-admission rollback that destroys the popped batch and releases
all caller-retained conversion and input references exactly once in both input
loops, without creating a process record or callback. Fault injection covers
validation, event, allocation, and pool-exhaustion errors and asserts buffer
markers. Post-admission failures use the dequeue-error settlement path. Keep
the active-API guard until the queue call returns.

A pointer-sized `DsGpuStreamHandle` is introduced in PR2A with the neutral public
session header. Versioned V2 callbacks/create structures carry it plus
acquire/complete lease APIs and completion events through preprocessing,
postprocess, video-template, DS3D, and transform interfaces while retaining
legacy CUDA layouts. V2 retains backing, parent `GstBuffer`, and stream control
blocks until custom work completes. A V1 adapter executes synchronously on a
specified default stream or rejects unsupported async behavior. Drain custom
work and delete contexts before destroying native streams. Separate V2
tensor-output metadata carries a backing token plus acquire/complete operations
through new versioned entry points; legacy public structures and C++ virtual
tables remain unchanged. V2 custom video processing declares `read`,
`in-place-write`, or `out-of-place` with completion leases. Assign sequence
numbers and insert records into the publication FIFO atomically under
lifecycle/admission synchronization before the first GPU command; that
insertion is admission, and `FLUSH_START` closes admission under the same
synchronization. Each asynchronous record has admission, queued-work,
device-complete, ready-to-push, published, failed, and cancelled states.
Normal completion and EOS publish only from the FIFO head after every
predecessor has published or terminally settled without a push; failed or
cancelled heads settle and are skipped, and EOS follows the final predecessor.
Add a delayed-head publication test and a flush-race ownership test. Returning
`Buffer_Async` transfers ownership
exactly once; pre-admission errors preserve caller ownership, and
post-admission errors settle terminally without pushing. The record carries
the COW buffer, parent references, and all leases, checks every HIP/copy/push
result, and holds an adapter reference until the post-call timestamp update
finishes. Completion means downstream GPU/VA/GL/peer leases drain; where
those leases cannot be attached, synchronously drain before `gst_pad_push`
because push return is not GPU completion. `FLUSH_START` closes admission and
drains/cancels records without pushes, `FLUSH_STOP` reopens, and EOS drains
in FIFO order. V1 conservatively deep-COWs before `ProcessBuffer` and requires
synchronous completion, or rejects undeclared writers on shared canonical
surfaces; `Buffer_Async` is allowed only through the V2 lease path. Object
encoding
uses the same acquire/complete lease model, retaining parent buffers, backing,
and frame/object metadata through `nvds_obj_enc_finish()`; V1 requires callers
to retain them until finish, and destruction drains jobs before scratch,
streams, or encoder context teardown. `finish()` makes crop metadata visible.
Split pixel, metadata, and filename lifetimes: V1 either completes crop/scale
synchronously before return or retains registered backing; snapshot arguments
and never require surface/stack metadata when attachment is disabled. Track
accepted jobs through `open/closing/closed`, wake bounded drains, settle errors
exactly once, and use per-job libjpeg `setjmp/longjmp` recovery. Migrate or
regression-test the OBB early-surface-release caller.
`NvBufSurfTransformConfigParams.cuda_stream` keeps its CUDA type, size, and
offset and is valid only for CUDA callers.

Generate the public-header inventory recursively from repository and installed
manifests, covering `.h`/`.hpp`, DS3D, nvinferserver, plugin custom interfaces,
Service Maker, and installed `sources/` layouts. Compile each header standalone
with its proper language/include path on a ROCm-only host, build stock parsers
without TensorRT, and run `static_assert` plus abidiff layout checks. Compare
old-CUDA-SDK versus refactored-CUDA ABI as well as CUDA-versus-AMD source ABI.
`NvDsInferContext_ApplyDynamicPropertiesToBuilder()` is CUDA-only; AMD rejects
TensorRT dynamic-property application during property setting or initialization
where an error status exists. API stability applies to portable entry points.

TensorRT-specific public custom model-builder interfaces remain available to
CUDA custom plugins and produce a clear AMD diagnostic before candidate loading.
Portable custom output parsers retain their source contract. A minimal
statically linked trusted launcher establishes a sealed mount namespace, hides
system preload files and unapproved payloads, then executes validated payloads;
real executables and public entry points use private launcher-only locations.
Before `exec`, validate the executable, `PT_INTERP`, complete `DT_NEEDED`
closure, RPATH/RUNPATH resolution, and ELF audit entries against the immutable
backend manifest. `PT_INTERP`, `DT_AUDIT`, `DT_DEPAUDIT`, `DT_AUXILIARY`, and
`DT_FILTER` are typed dependency edges, not optional metadata. Resolve each
consumer independently with `$ORIGIN` expansion, local and inherited RPATH
before `LD_LIBRARY_PATH`, `LD_LIBRARY_PATH` before RUNPATH, explicit cache
entries, and architecture default paths. Environment search paths split on both
`:` and `;`; ELF RPATH/RUNPATH token parsing is unchanged. Ancestor RPATHs propagate through the
full dependency tree and expand against the ancestor that declared them;
RUNPATH is not inherited. Unsupported expansions fail closed. Bind every result to its canonical physical path and SONAME, reject
undeclared or unexplained aliases and NVIDIA targets, and recursively require
nonempty outgoing edges for every physical dependency. Explicitly include native
Python extensions such as `_pydeepstream` and their closures. Repository DSOs
are constructor-free for
backend selection and route every `dlopen`/ctypes load through one checked
loader with transitive dependency validation. The launcher preflights every DSO
in trusted GStreamer paths and its dependency closure before process start, then
uses origin-relative RPATHs, trusted paths, and a validated registry. It sanitizes `LD_PRELOAD`, `LD_AUDIT`, and both versioned and
unversioned GStreamer path/registry variables. Backend-owned GLVND/VA
configuration selects and preflights the third-party driver closure, including
`__EGL_VENDOR_LIBRARY_FILENAMES`, `__GLX_VENDOR_LIBRARY_NAME`,
`LIBVA_DRIVER_NAME`, and `LIBVA_DRIVERS_PATH`. Service Maker derives module
paths from `DS_ROOT`, replaces inherited plugin paths, validates or rejects
`NVDS_MODULE_PATH`, and pins both `GST_PLUGIN_SCANNER_1_0` and
`GST_PLUGIN_SCANNER` to the validated scanner. A single GStreamer load gate
covers Service Maker, automatic loading, and the scanner, restricting every
closure to the preflight allowlist and validating `gst_plugin_get_filename()`
immediately before explicit loads. Load the complete verified closure from a
private read-only snapshot or sealed mount with resolved dependency paths;
mutable roots copy verified bytes into that snapshot before admission. Test file
replacement and parent-symlink swapping between validation and loading.
Enforcement starts before any payload constructor in a sealed,
escape-restricted mount namespace containing only approved payloads for the
whole process tree; a process-wide loading interposer supplements that
namespace but is not a standalone alternative. Drop mount/admin capabilities
and prevent children from creating another namespace or executing outside the
approved snapshot. If a sealed namespace is unavailable, AMD startup fails
closed: exec/dlopen hooks alone cannot intercept the ELF interpreter, startup
dependencies, or `/etc/ld.so.preload` before constructors run. The primary
snapshot also hides system preload files and executes the complete verified
recursive closure from immutable storage. Replace shell-based filesystem
operations with filesystem APIs and other shell launches with direct checked
spawns; `system()`/`popen()` grandchildren cannot be mediated by preflighting
the immediate shell. The dynamic gate covers `dlopen`,
`dlmopen`, and ctypes; new link-map namespaces are rejected or receive
identical immutable allowlist and closure validation before every load,
including constructor-time nested loads. `dlopen(NULL)` performs no new file
load: either replace it with registered built-in processors or validate the
resolved symbol's owning link map against the admitted main-program/global
closure while preserving RTLD semantics. The checked scanner/child launcher
receives serialized immutable allowlist state and sanitized environment; audit
the complete process tree and constructor side-effect sentinels for `execve`,
`execl`, `system`, `popen`, `dlmopen`, and load-then-`dlclose` fixtures in
parents and children rather than relying on `/proc/self/maps`. Include a PR1
built-in-processor fixture and PR8 integration coverage. Direct NVML/NVTX loads
move behind the neutral runtime before consumers.

AMD DSOs require backend notes; legacy CUDA DSOs without notes use a
CUDA-only compatibility path after dependency validation. Old CUDA custom DSOs
must load on CUDA and be rejected on AMD. Tests include a constructor-only
wrong-backend dependency, poisoned environments/registries, old-CUDA fixtures,
and `/proc/self/maps` audits proving the wrong constructor never runs.

### 5.2 MIGraphX behavior

- Load ONNX directly; optionally load a validated MIGraphX serialized program
  cache through `model-engine-file` with a distinct documented format. Add
  `model-engine-format=auto|tensorrt|migraphx` with authenticated magic/sidecar
  identification in auto mode. ONNX fallback is allowed only for a positively
  identified TensorRT cache when ONNX is also present; a selected MIGraphX cache
  must pass validation and load or fail initialization, and unknown formats
  never trigger ONNX fallback. When an existing config supplies both a
  positively identified TensorRT cache and ONNX, AMD uses ONNX and logs that the
  backend-specific cache is inapplicable. A TensorRT-only config fails before
  model deserialization.
- Cover every public `networkMode` value. FP32, FP16, and INT8 require their
  explicit supported path. `BEST` attempts INT8 only when its complete
  fixed-shape calibration contract succeeds; otherwise it selects FP16 and logs
  the resolved mode and reason. It never emits uninitialized INT8 or silently
  falls back to FP32. Requested `BEST`, resolved mode, fallback reason, and
  actual binding precisions are cache keys. `useStronglyTyped=true` disables
  weak-mode negotiation and `BEST` fallback and rejects any input/output type
  mismatch before execution; `false` permits the documented `BEST` fallback.
  Include strongly typed RT-DETR tests with nonempty detections and numerical
  comparisons, plus every accepted and rejected mode/cache transition.
- Support static and configured dynamic batches, FP32, FP16, and explicitly
  validated prequantized INT8 Q/DQ ONNX. Define accepted Q/DQ placement,
  zero-point, per-axis/per-tensor, activation/weight types, and output
  dequantization; reject unvalidated forms before compilation. Built-in INT8
  calibration is limited to fixed shapes. Every sample contains exactly every
  required model input once with no unexpected names, valid datatype/layout/
  storage, and finite values in deterministic order. The corpus is nonempty,
  with visitation counts for every selected capture site; unvisited/default
  slots fail, while legitimately measured all-zero tensors use an explicit safe
  scale. MIGraphX calibration uses symmetric per-tensor max-abs
  `dot`/`convolution` coverage. TensorRT calibration tables, entropy calibration,
  and missing calibration inputs fail explicitly. Compare scales against an
  independent implementation of the same pinned algorithm/corpus with `atol`,
  minimum-scale, rounding, and saturation rules, then compare per-layer and
  end-to-end accuracy, including omitted multi-input rejection.
- Define a versioned portable calibration manifest/key covering ordered samples
  and digests, input signatures/layout/storage, capture sites, quantization
  rules, and preprocessing, with explicit `int8-calib-file` precedence and cache
  behavior. Pin a MIGraphX patch or use a DeepStream-owned implementation that
  validates every input, reports every capture-site visit, rejects nonfinite
  captured activations, and accounts capture/temporary allocations in the device
  budget.
- Use a checksummed versioned cache sidecar. Hash the ONNX graph and every
  external initializer/weights blob transitively, plus the ordered calibration
  corpus, quantization operator lists, full input shapes/profiles/batch,
  preprocessing, precision and actual kernel precision, and the canonical
  ordered per-binding name/index/datatype/format/layout manifest. Include fast-math,
  compile-mode, offload-copy, output-contiguity, MLIR/tuning/backend options,
  environment overrides, canonical symbolic-dimension/loop parser options,
  DeepStream graph-rewrite/custom-op revision, MIGraphX commit,
  HIP/compiler/MIOpen/rocBLAS/rocMLIR/hipBLASLt versions, GPU architecture, and
  ABI identity. Validate loaded shapes, outputs, graph, and target; reject every
  mismatch before deserialization or execution. Add negative cache-hit tests
  changing only `output-io-formats` or the manifest. Hash and length-check the
  exact serialized payload and deserialize only those verified bytes. Split
  sidecar checks before deserialization from graph, binding, and target checks
  afterward. Cache-only operation requires a self-contained versioned trust
  format carrying every required identity; otherwise original ONNX and external
  blobs are mandatory. Publish payload and sidecar as one immutable,
  content-addressed generation and call filename-based `migraphx_load` only on
  that verified read-only generation, never the replaceable user path; all
  external-weight references resolve to their verified immutable slices. Add
  payload-swap synchronized between hashing and deserialization, truncation,
  cache-only, and interrupted-write tests.
- Parse the exact hashed ONNX buffer and supply verified external-data slices
  via `set_external_initializer`, retaining each complete verified blob through
  every lane's compilation; never hash and then parse a replaceable pathname.
  Validate each tensor's `location`, optional `offset`/`length`, checked integer
  addition, and file extent, then pass `blob.data() + offset` with exactly that
  tensor's declared byte length (the complete remaining extent when length is
  absent). Multiple tensors may share one file only with their own verified
  slices. Reject unsupported sparse external initializers and sparse
  tensor-valued attributes before compilation. Require inline serialized
  literals, or authenticate and atomically publish every serialized-weight
  generation with the payload before deserialization. Walk every nested graph
  and tensor-valued attribute, require one-to-one hashed initializer coverage,
  reject unnamed/ambiguous references, and disable filesystem fallback. Test
  two tensors sharing one blob at nonzero offsets, out-of-range/overflowing
  slices, changing each external file independently, parser options, graph
  rewrites, and dependency versions.
- Compile a bounded admissible shape set at initialization. Exact-batch dynamic
  programs or exact compiled specializations are the default; finalize every
  admissible concrete shape and dynamic submodule during initialization and
  statically reject remaining runtime-compilation/code-object JIT operators.
  Runtime cold-shape compilation is opt-in and uses bounded queues and memory
  reservations. PR0A/PR5 install a compiler-invocation sentinel and assert no
  invocation for the first non-optimal admissible shape in the default mode.
  Padding is allowed only after proving per-sample independence and fixed
  per-sample output shape for the graph, using deterministic values, stripping
  padded outputs, and comparing against exact execution. Batch reductions,
  normalization, NMS, TopK, and global selection are presumed unsafe for padding.
- Enforce a per-device memory budget, LRU eviction only for idle programs with
  no returned-output aliases, cross-process single-flight compilation with
  atomic publication, and bounded compile queues. Isolate MIGraphX/MIOpen cache
  roots per backend. Disable affected MIOpen fusion by default. An enabled
  external problem-cache path includes ordered problem identities and payload
  digests in the program trust key, binds the validated cache generation during
  deserialization, publishes program and cache as one generation, and
  serializes read-merge-write across all compilation keys and processes.
  Concurrent different-model, missing-cache, changed-cache, and stale-generation
  tests must prove no entry loss or silent retuning.
- Independently parse/load/instantiate every runtime MIGraphX program and GPU
  context; copied program handles do not define independent lanes. Use a scoped
  HIP device guard around construction, allocation, submission, events, copies,
  custom GPU callbacks, deferred release, and destruction: select the lane
  device, perform the operation, and restore the caller's previous device on
  every exit. Validate stream/event/pool device identity before admission and
  test alternating devices on different caller threads. Pin one HIP
  stream to each lane and serialize its submissions. Stream switching is outside
  the initial AMD contract. Bridge caller producer streams into the lane and
  consumer streams out of it with recorded events. Use per-lane input tensors
  gated by the previous `inferDone`, or per-batch input allocations. Store
  `inferDone`, `outputDone`, and input-consumed state per FIFO batch and never
  re-record an event with outstanding waiters. Add per-record
  `inputConsumedDone`: when an exposed output aliases an execution input and
  requires bounce or dense conversion, it is the `outputDone` event. Gate both
  lane-input reuse and `returnInputFunc` on that event, including preprocessing
  writes, with an immediate-next-batch delayed-copy alias test. Preserve distinct
  callback timing for ordinary frames and caller-supplied preprocessed tensors.
  Initially force single-context/single-stream compilation. Pin an inspection
  interface covering recursive compiled instructions, every finalized target/
  context, and participating queues/stream counts, and fail initialization when
  that provenance is unavailable. After compilation, deserialization, and
  finalization, checked validation requires exactly one finalized runtime
  target/context and one admissible stream; the pinned `program::eval`
  context-count assertion is not a release-build validator and
  `experimental_get_context()` is not a counting API. Reject compiled/
  deserialized programs containing `gpu::set_stream`, `gpu::record_event`,
  `gpu::wait_event`, or multiple context streams. Add a release-build crafted
  multi-target cache rejection test before any command or callback. Otherwise
  retarget and join every internal stream before `inferDone`, make internal
  events per-batch, track all participating streams, and test secondary-stream
  teardown and scratch reuse.
- Require a versioned per-model binding manifest for every input, ONNX graph
  output, and generated HIP replacement output: neutral `bindingIndex`,
  output-vector ordinal, public name, input flag, datatype, dimensions, layout,
  and vector format. Generate it from the pinned TensorRT engine where available
  and require an explicit conversion manifest otherwise. Reject positional/raw
  consumers without a validated manifest. Bind generated `main:#output_i`
  parameters by exact generated name and **flattened post-`replace_allocate`
  allocation-alias ordinal**, never graph-output ordinal or unordered iteration.
  Keep host-buffer binding indices distinct from output-vector ordinals.
  Compile a second mapping from every MIGraphX return ordinal to its generated
  parameters, alias-view transform, shape/offset/extent, and storage provenance;
  group repeated allocation identities before selecting direct or bounce mode.
  Reject tuple/sequence/optional exposed outputs until a versioned nested
  manifest and traversal implementation exists. Direct mode validates required
  pool pointers and shapes with a one-to-one binding; multi-alias outputs use an
  explicit ordered provenance list, bounce where permitted, or reject
  device-direct initialization. Add multi-alias ordinal-gap and nested-output
  rejection tests.
- Validate `shape.standard()` for every exposed output or insert an explicit HIP
  contiguous conversion. Unchanged generic raw-output/tensor-meta paths accept
  only dynamic batch with invariant per-frame dimensions and dense strides.
  Data-dependent outputs such as NMS require a fixed, bounded, packed legacy
  representation with compatible valid-count semantics; otherwise reject the
  affected raw/tensor path during initialization and leave its parity entry open.
  For dynamic batch with invariant per-frame dimensions, actual outputs must
  equal the published signature and storage uses maximum batch. All other dynamic
  outputs require a V2 release-owned per-batch layer snapshot or rejection of V1
  raw/parser/tensor-meta paths. Pool size is the checked maximum byte extent over
  the admissible shape set. Reject zero-element inputs, exposed outputs, and
  capture sites until supported, or patch empty-capture calibration and define
  a legacy representation while removing every nonzero assertion. Add empty
  input/output and zero-detection tests.
- Define per-execution output shapes, allocation bounds, logical lengths, and
  parser-visible metadata within that public dense ABI. Test models whose
  TensorRT and ONNX output orders differ and unchanged positional custom parsers.
- Validate every supplied tensor name, uniqueness, rank, datatype, full
  dimensions, and pointer. For each ONNX graph input backed by an initializer,
  make a DeepStream-owned graph copy, remove that initializer, and retain its
  verified value and external-data slice as a lane-resident default so the stock
  MIGraphX parser creates a named runtime parameter. Apply this recursively to
  nested graphs and tensor-valued attributes without enabling filesystem
  fallback. Bind the rewrite revision, original graph/default digests, parameter
  names, shapes/datatypes, and binding identities into every compiled cache.
  Verify default-only inference and successive distinct per-batch overrides on
  independent lanes, and require identical output signatures and numerics; reject
  the model when the rewrite cannot preserve them. The merged execution
  parameter map resolves every input exactly once from a caller tensor or
  validated lane-resident initialized default; a supplied tensor overrides its
  static default for that batch while preserving current behavior. Require
  matching batch and repeated symbolic
  dimensions. Check the complete signature against
  the admissible set and calculate output bounds with checked arithmetic before
  allocation or submission.
- Pass the known lane stream to `run_async` and record `inferDone` on that same
  stream immediately after successful submission. With offload copies disabled,
  MIGraphX generated outputs are caller-bound parameters. Use exactly one mode:
  **direct** binds DeepStream output-pool storage and retains it until
  `releaseBatchOutput()`; **bounce** binds per-lane storage and copies it to the
  pool. Direct exposure requires a pinned post-`replace_allocate` provenance API
  that maps generated parameters to allocation identity, view transform,
  offset/extent, and storage ownership, followed by runtime pointer/extent
  checks. Until that API exists, use returned `arguments` for bounce mode and
  permit direct mode only for a validated one-to-one mapping; do not infer
  provenance from public names, shapes, or ordinals. Input, literal, scratch,
  and MIGraphX-owned aliases always bounce
  into the pool after `inferDone`, retaining their sources through `outputDone`;
  otherwise reject them. V2 owning snapshots are a separate release-owned
  exposure kind. Distinguish C-handle/container ownership, argument-owned
  buffers, and nonowning parameter/literal/preallocation views. Retain the
  returned `migraphx::arguments` container and extracted argument values through
  `outputDone` and any V2 exported snapshot, and retain all inputs, programs,
  contexts, and streams needed by nonowning views for the applicable lifetime.
  Derive direct/bounce provenance from compiled mapping plus runtime
  pointer/extent checks, not the mere presence of an argument wrapper. Test
  MIGraphX-owned, input-parameter, literal, and scratch-backed returns.
- Require `hipStreamWaitEvent(copyStream, batch.inferDone, 0)` before dense
  conversion or bounce D2D/D2H copies, then record `outputDone` on the copy
  stream. `inferDone` is sufficient only for direct zero-copy output with no
  post-inference work. Every batch with dense conversion or D2D/D2H copies waits
  on `outputDone`; converted output uses bounded dense destination storage or
  bounce mode. Bounce/result/scratch reuse is ordered after the prior
  `outputDone`. Output release uses `delivered → retiring → free`: atomically
  consume the delivery into `retiring`, keep the slot unavailable, drain
  downstream reads, run every output/member deleter, clear caller fields, and
  only then publish the slot as free. For unchanged V1 device exposure, use a
  checked conservative same-device `hipDeviceSynchronize` before reuse and
  reject cross-device consumers, or reject V1 device-direct/device-bounce
  exposure and require host-owned output or V2 leases. Failed drains quarantine
  the slot. Apply the rule to raw callbacks and both stock tensor-metadata
  implementations; never return a slot to the free queue before deleters run.
  Test delayed GPU reads immediately before metadata unref/callback return and
  pool reuse, plus deleter reentry and duplicate/late release. V2/tensor-output
  consumer leases keep direct and bounce storage checked out until downstream
  GPU reads drain.
- Assign context-level sequence numbers and a FIFO of batch records with
  terminal success/failure status. Serialize the complete dequeue-head wait,
  parse, temporary-output construction, and FIFO publication under one dequeue
  lock (the simple supported V1 contract), rather than popping independently
  into shared layer/object scratch. A concurrent-wait alternative requires
  per-record parser state and sequence-gated publication and is outside V1.
  Failed heads drain submitted work, skip parsers, release storage only when
  safe, and allow later records to dequeue; deterministic context poisoning is
  the alternative for unrecoverable errors. Add a delayed-head/two-consumer
  regression test that proves input-order publication and isolated parser
  buffers.
- Parser allocations live in per-frame RAII scratch with matching deleters for
  masks, labels, attributes, maps, and context-owned object-list entries.
  Ownership transfers to the caller only after the whole batch succeeds; every
  returned failure, partial append, allocation failure, or C++ exception
  destroys the temporary and remaining scratch exactly once. Catch all
  parser/allocation exceptions at the context and C ABI boundaries, convert
  them to terminal failed records after drain, and leave the caller's output
  unchanged rather than letting exceptions cross C.
- Destruction uses `open → closing → draining → closed` states and an active-API
  lifecycle guard: reject new work, close free-slot/process/compile queues,
  wake producers and dequeues with a shutdown status, drain GPU work/callbacks,
  wait for entered calls to leave, then free state. Input completion callbacks
  run on a dedicated completion dispatcher after event waits, never in a HIP
  driver callback. Raw-output callbacks likewise dispatch without holding
  lifecycle/submission locks. Define permitted reentry: destruction requested
  from callback or output threads marks closing and defers drain/join/final
  release to another thread, never self-joining or self-draining. Cover C++ and
  GStreamer callback-triggered teardown as well as C API external quiescence.
  Only successfully delivered outputs require `releaseBatchOutput()`; failed,
  cancelled, parser-rejected, and destruction-discarded records recycle
  internally after drain. Teardown is deferred for exported outputs: retain
  context state, output storage, required streams/events, runtime state,
  inference/backend modules, element metadata-release modules, and custom
  libraries until every exported lease is released, with late lease release
  valid exactly once after element destruction. Alternatively move late-release
  thunks into a permanently loaded core module. Detach or replace element
  logging and `userCtx` pointers at element close so late releases never invoke
  a destroyed element. Apply the same state machine to C++
  `INvDsInferContext::destroy()` and destructor/shared-pointer deletion. Test
  plugin unload, model replacement, custom-library unloading, late logging, and
  final metadata release in that order. The public C API requires external
  quiescence and release before `Destroy`, or uses persistent
  handle/control-block indirection for concurrent destruction and late releases.
- Construct every output transactionally in a value-initialized temporary with
  tracked member ownership, especially `priv`; leave the caller's existing
  output and ownership unchanged on dequeue entry and every failure. Propagate
  all four `parseEachBatch()` wrapper statuses. On failure, destroy only
  initialized temporary members and scratch, mark the FIFO head failed, and
  recycle storage after drain. On success, append completed arrays to the caller's
  `batchOutput` as the public declarations specify, preserving prior results;
  first record and regression-test any conflicting CUDA replacement behavior
  rather than silently changing the public contract. Value-initialize both stock
  elements' POD `batch_output` members before their first dequeue. Represent
  `priv` as a composite ownership node retaining every appended delivery and
  releasing each exactly once, because one token cannot independently release
  multiple deliveries; otherwise adopt explicitly documented replacement
  semantics that require an empty output.
  Null/non-delivered release is a no-op and stock-consumer release ownership
  arms only after successful dequeue. Add prepopulated-output, failure-path,
  and two-successive-dequeue tests.
- Bind `batchOutput.priv` to context, sequence, and checkout generation and
  atomically consume that delivery on release. Stale or duplicate releases leave
  pool state unchanged.
- Pin a MIGraphX patch that scope-guards queue restoration inside
  `program::eval` on every exit and checks/propagates every MIOpen and rocBLAS
  stream-setter result during binding and restoration. Existing handles left
  on another stream invalidate lane `inferDone`, so setter failure routes
  through lane poisoning, participating-stream drain, and exactly-once
  terminal settlement. Validate with PR0A exception-after-partial-submission
  tests and fault injection on existing handles during later batches and
  restoration. Alternatively poison and destroy an affected lane after a
  `run_async` error. On lane poisoning, atomically reject new assignments and
  mark every undelivered record on that lane terminally failed exactly once.
  Drain inference/copy streams and every participating internal stream on both
  success and failure, restoring the originally bound stream and library
  handles; an exception after `gpu::set_stream` must retain inputs, scratch,
  and outputs until all secondary work drains. The required MIGraphX patch
  drains every submitted/participating stream before evaluation-local result,
  output, scratch, and context owners unwind, or returns an error object that
  transfers those owners to DeepStream; `migraphx::call()` throwing without an
  output container cannot authorize their destruction. Test a later
  instruction failing after secondary-stream submission. Settle callbacks
  outside locks,
  wake dequeue waiters, and defer lane destruction until records and exported
  leases drain. Context-wide poisoning is an acceptable simpler alternative.
  Define submission,
  event, and copy failure transitions with exactly-once input callbacks. Test
  injected failures with later queued batches and active destruction, plus
  back-to-back/out-of-order execution, pool exhaustion, and parser retention.
- Pin or patch MIGraphX so GPU allocation failure is a hard error rather than
  its upstream `hipHostMalloc` fallback. Inject scratch/output OOM, account all
  allocations in the memory policy, and reject unexpected host-backed arguments
  before execution or exposure.
- Use an execution-environment allowlist and sanitize `MIGRAPHX_TRACE_EVAL` in
  launchers. Pin a MIGraphX production patch that removes ambient environment
  lookup from `program::eval`, or capture an immutable validated execution
  configuration before workers start; precheck alone cannot close a concurrent
  `setenv` race. Test initialization poisoning and a concurrent `setenv` during
  `run_async`, proving ordinary execution adds no tracing, finish, or host
  copies.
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
With host copies disabled, host entries are explicitly null/invalid and device
entries are valid and synchronized. The direct/bounce × host/device exposure
matrix defines every combination; no path performs pointer arithmetic on null
host entries, including raw callbacks, dumps, and tensor metadata. Host-only
parsing, dumping, and callbacks are rejected at initialization or adapted, with
tests proving valid device values and no D2H copies.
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
server, core, backend, and client commits. Source-build a HIP Triton ONNX
Runtime backend using the MIGraphX execution provider, or select a separately
implemented standalone backend that passes the same tests; the upstream
CUDA-only Triton ONNX Runtime backend and an execution provider by itself do
not supply `libtriton_onnxruntime.so`. ROCm PyTorch, Python, and required custom
backends are pinned individually. PR0A includes an in-process C-API/HIP-memory
spike, validates generated `tritonserver.h` against the selected server ABI,
and executes a minimal ONNX model in-process with CPU execution disabled,
verified MIGraphX placement, and HIP response allocation. If that backend
cannot be produced and executed, leave the entry open. Build a matching AMD
`libgrpcclient` without the NVIDIA client SDK, CUDA IPC, or CUDA event
dependencies, and audit both closures. PR0A records exact ONNX Runtime,
MIGraphX execution-provider, server/core/backend/client commits, HIP conversion
patches, and closure evidence; PR1 reproduces that graph offline in `DEPS_ROOT`
with CUDA/TensorRT providers disabled. Every AMD Triton session sets
`session.disable_cpu_ep_fallback=1` and records final nested-graph node/provider
assignments for every supported model, shape, and precision, rejecting any CPU
kernel. Apply §5.2's bounded admissible shapes, initialization-time finalization,
no-runtime-JIT default, complete graph/provider/precision/toolchain cache key,
corruption rejection, and atomic content-addressed publication to the ORT path.
Test cold shapes, precision-only cache collisions, truncation, concurrent cache
access, and deliberately unsupported operators. Inventory and clear all
`ORT_MIGRAPHX_*`, MIGraphX, and MIOpen environment overrides in the launcher or
patch the provider to consume only validated per-model settings, including FP16,
INT8/calibration, cache path, and tuning in server/cache identities; add
poisoned-environment tests.

Extend `NvDsInferInitializeInputLayers` semantics to every nvinferserver
transport and model generation: initialize before request admission, retain
host storage through host/HIP upload, select storage by transport and device,
and define replication or sharing for concurrent instances. Test fixed
secondary inputs without a custom processor for C-API, gRPC, and simple
contexts, including multi-instance and late-model-replacement cases.

Split server-independent gRPC support from the C-API module or load C-API on
demand, and test full/simple remote contexts with `libtritonserver.so` absent.

Define a per-transport/config-key matrix for input sharing, `output_mem_type`,
pools, synchronization, and copy reporting. HIP output/shared-memory transport
requires paired client/server register/query/unregister, mapping,
acknowledgement, and disconnect protocols; otherwise defer it as open and
require host/system-shared transport with explicit rejection of GPU-output
requests. Extend the matrix across raw callbacks, tensor metadata, custom
processors, and every postprocessor: populate correct host/device fields with
readiness synchronization, use an accounted D2H representation where required,
or reject unsupported combinations during initialization, including GPU output
with no postprocessor. Implement `TRITONSERVER_ResponseAllocatorQueryFn_t` and
validate actual response memory type/device against the request generation,
with CPU- and GPU-preferring backend tests and explicit device IDs. Accept
`tensor_name == nullptr` and `byte_size == nullptr` independently and together
without relying on output identity or size; subsequent actual allocations are
validated independently. Test null name, null size, both null, and
changed-actual-allocation cases. System
shared memory is allowed only for same-host/shared-IPC-namespace deployments
with nonce-based names and object/size validation; cross-host or unverified
namespaces require host-copy transport. Before any callback, parser, or output
publication, transactionally validate response model/version/correlation and
generation identity, the exact requested output set, each actual datatype,
rank/batch semantics, dimensions, checked element-count/byte-extent arithmetic,
and pointer or shared-region bounds against that response generation. Empty
ranks, wrong batch, short buffers, scalar assumptions, and trailing/overlapping
regions reject the whole response. BYTES tensors use their separately validated
length-prefixed representation rather than configured numeric metadata. gRPC
shape access checks nonempty dimensions before indexing. Test wrong type,
shape, extent, identity, and generation with host, HIP, and shared transport.
Separate direct C-API HIP buffers, local gRPC HIP IPC, and host/system-shared
transport. HIP IPC uses client/boot nonces and unique request IDs, validates
base/offset/size/device before registration, rolls back partial registrations,
and unregisters only after confirmed consumption.

Canonicalize every server-affecting option, including ordered backend configs,
CUDA memory settings, and control mode. Key shared server instances by that
effective configuration or reject mismatches before reuse, with two-context
tests varying each field.

Use AMD-only backend and repository-agent directories under `DS_ROOT`, validated
before server creation. Add per-option dispositions for minimum CUDA compute
capability, CUDA memory pools, backend directories, and backend-specific
settings. Produce validated AMD configs for TensorRT and existing
`onnxruntime_onnx` repositories from the same model sources, preserving
model-repository and model-mux semantics without CPU fallback. Test with a
poisoned `/opt/tritonserver/backends` and NVIDIA client SDK absent.

Implement remote gRPC with explicit system-shared-memory or host-copy
accounting; CUDA IPC registration is never reused for HIP. Define one neutral
input/output ordering contract across C-API, gRPC, and simple contexts:
propagate wait failures, prove the server's output-readiness guarantee or bridge
a completion event into GPU postprocessing, and test delayed nondefault-stream
producers and array-only events. Local HIP shared memory uses the versioned
handle/fence contract.

Use shared callback state independent of backend lifetime and track outstanding
requests. Add a process-wide `(server, model)` registry with context and request
leases across all versions; serialize load/unload with request admission,
prohibit per-backend unloads, and wait for server-side quiescence before shared
region or server teardown. `TRITONSERVER_ServerUnloadModel` returns before the
model and dependents finish unloading, so pin an administrative completion API
that reports full dependent unload or retain old generations until successful
error-checked `ServerStop`; readiness polling is not a destruction barrier.
PR0A includes this lifecycle spike, and PR8/PR9A verify old backend resources
remain valid through drain and are reclaimed only after completion. Resolve
floating versions to a concrete version and
configuration fingerprint and bind metadata, pools, preprocessors, requests,
callbacks, and outputs to that generation. Include model-artifact/override
digests and a successful-load serial, or reject same-version artifact reload.
Discover the complete nested ensemble dependency graph atomically with cycle
detection, shared-node leases, and concrete fingerprints for every node;
dynamic Python/BLS/custom backends require dependency manifests or reject
transparent replacement. Route new requests atomically to a replacement while
retaining old generations through drain, or reject floating versions when
replacement is enabled.

Transparent mutation/replacement is limited to owned in-process servers or
servers with administrative exclusivity; shared remote endpoints reject it.
Lease the complete nested ensemble dependency graph, including shared
components. Add `(server identity, model generation, correlation ID)` sequence
leases covering START through END/error/timeout/teardown and define collision
and idle-sequence replacement behavior.

Define one per-request state machine for admission, input readiness/consumption,
submission, response parsing, cancellation, and destruction across C-API, gRPC,
and simple contexts. Every path settles callbacks/futures exactly once and
releases request/result/allocator ownership. Retain inputs until
`TRITONSERVER_REQUEST_RELEASE_ALL`. Every exported output holds a generation
lease strongly retaining its native response, response allocator/callback state,
model generation, shared region, and native server, independently of the last
inference context. Defer `ServerStop/Delete`, model teardown, allocator
destruction, and shared-region unregistration until all response and downstream
leases drain; test output release after the final context is destroyed.

Distinguish local callback completion from remote server consumption and
unregister acknowledgement. Cancellation means cancel-then-drain
FINAL/request/allocator releases with bounded deferred cleanup. On timeout,
disconnect, or cancellation without a server-consumption/unregister
acknowledgement, quarantine and retire the allocation until acknowledgement or
controlled server teardown completes; a client timer never authorizes reuse.
Test server access after client timeout. Apply configured deadlines and closing/
draining cancellation to metadata, readiness, repository, shared-memory, load,
and unload calls as well as inference. Pin a cancellable/deadline-capable
in-process administrative API; if it does not provide bounded load/unload under
concurrent deinit, leave that in-process parity entry open rather than claiming
bounded teardown. Specify eventless-input ordering, decoupled-response
aggregation or initialization-time rejection, and error paths that cannot invoke
both error and success. Sequence identity includes server, model generation,
sequence/correlation ID, START→END/error/timeout settlement, and collision/
idle-expiry handling. Separate mandatory shape
initialization from optional execution: initialize fixed shapes without
inference and reject unresolved dynamic shapes or use a bounded isolated probe.
Validate or disallow repository `model_warmup` for unsupported
stateful/decoupled models before loading. Inspect `sequence_batching` before
warmup: derive shapes without inference or run a bounded isolated START/END
sequence with complete cleanup, and define `disable_warmup` per transport with
client deadlines/cancellation. Deliver each non-final decoupled
response in order with independent ownership, settle exactly once at FINAL with
defined empty-final behavior, and allow aggregation only as an explicit bounded
per-model policy; otherwise reject decoupled models during initialization.
Use `StartStream`/`AsyncStreamInfer` with request-ID demultiplexing, response
identity checks, `stream_timeout`, null/empty-FINAL handling, and drained
`StopStream`. Serialize each shared gRPC client with a submission mutex or
single queue covering inference and stream lifecycle with callback-safe
teardown, tested with concurrent full/simple contexts.
Drain or cancel before backend/model/server destruction and wake blocked public
`deinit()` calls. Return actual readiness booleans and pass configured versions
consistently.
Replacement tests use two versions with distinguishable outputs and verify the
actual response model/version through load, route, rollback, unload, and
in-flight inference.

Lock protoc, protobuf, gRPC, static c-ares/abseil/re2/SSL/crypto, and every
`FetchContent` repository to immutable commits; generate protocol sources from
those pins and verify exports/digests and one process closure. PR8 also covers
simple C-API/gRPC contexts, wrapped/string buffers and exactly-once free
callbacks, stateful sequence start/end, LSTM feedback, errors, and teardown.
A link-time dummy `libtritonserver.so` never counts as validation. An
unsupported in-process AMD server leaves that portable parity entry open.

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
HIP ordinal to DRM render node by PCI BDF against `/sys/class/drm/renderD*`.
Propagate adapter-created `GstVaDisplay` or rocDecode context through VA handling
and resolve/match the EGL device to the same HIP/VA PCI identity; validate any
measured cross-device path. Test simultaneous codecs on different BDFs and
assert actual device paths. Preserve `GstVideoCropMeta` and either apply it
correctly downstream or normalize the visible ROI in `NvBufSurface` according to
the NVIDIA baseline. Test nonzero top/left/bottom/right crops, odd sizes, and
crop changes during renegotiation.
Evaluate rocDecode as the decode core in PR0A because it already demonstrates
VA-to-HIP import and parser control; adopt it where it satisfies the property
and frame-pool contract, with GStreamer VA elements as the alternative.

The implementation maps each codec/profile/level separately, including the
repository's nonstandard layouts: 12-bit NV12 advertised as `I420_12LE` remains
semi-planar, and `NV16_10LE32` carries P216 rather than literal 30-in-32 samples.
Publish exact caps↔DRM↔`NvBufSurface` mappings for those quirks and the supported
8/10/12-bit HEVC 4:2:0/4:4:4 matrix. Validate quirk plane contents with
unmodified DeepStream/NVIDIA-aware NVMM consumers implementing the same
exceptions and with actual P216 encode. At a generic GStreamer boundary,
convert to a standard format/caps pair or reject negotiation; test that path
separately because stock `I420_12LE` describes three planes and generic
`NV16_10LE32` does not communicate P216. The initial host has VA-API H.264,
H.265, VP9,
AV1, and JPEG decode and H.264, H.265, and AV1 encode factories; availability is
probed at runtime rather than assumed for all AMD GPUs. Acceptance includes
actual decode/encode/decode round trips, not only a DMA-BUF sink.

Define forward/reverse seek, flush start/stop, GAP, segment/rate replacement,
reference-picture drain/reset, and timestamp continuity/reset behavior. A flush
invalidates pre-flush output and DPB generations without prematurely recycling
leased surfaces; seeks drain stale references before decoding the new GOP, and
reverse playback reproduces the recorded baseline or remains explicitly open.
Test queued seeks, reverse rates, flush concurrent with resolution change, DPB
reset, and absence of pre-flush output.

PR3 includes the seven runtime-update event types and SEI behavior: exact
structure fields/routing, decoder drop/skip/low-latency, encoder bitrate/IDR/
intra/GOP changes, SEI ownership, UUID matching, and `attach-sei-timestamps`.
Assign the checked DeepStream bits/sec value directly to VA-API
`VAEncMiscParameterRateControl.bits_per_second`, define `target_percentage`
separately for VBR, and verify actual encoded bitrate at 4 Mbit/s and after
dynamic updates. Map immediate/timestamped force-key-unit requests,
`all-headers`, `count`, and duplicate coalescing; assert IDR placement and
SPS/PPS/VPS NALs. Traverse every `VACodedBufferSegment` while mapped, applying
`size`, `bit_offset`, and `next` with checked byte/bit arithmetic to reconstruct
ordered output. Never assume one segment contains the frame. Define explicit
per-status handling, including frame-size overflow and bad bitstream, and
suppress partial/corrupt publication. Test multi-NAL/multi-slice streams,
forced overflow, malformed-driver status, and partial failure.
Hardware encoder requests fail when unavailable; CPU x264/x265 fallback requires
explicit opt-in host mode with copy reporting and an open hardware-parity entry.
Test unavailable factories/profiles and prove no silent CPU encoder selection.

PR0A adds a display spike for negotiated linear DMA-BUF import into the selected
GstGL/window-system path, system-scope HIP-write completion, multi-plane formats,
modifiers, headless surfaceless operation, and teardown. Generate the complete
NVIDIA display property/caps baseline and define sync/QoS, aspect ratio,
cropping, geometry, display selection, latency, EOS, and error behavior before
adapter parity. Implement every `GstVideoOverlay` method, including window
handle/expose calls cached before child creation and later forwarding. Emit or
forward `prepare-window-handle` before internal window creation and
`have-window-handle` after selection, and test early direct calls and late bus
handlers with cached expose/rectangle calls.
assign `nvegltransform` an AMD implementation or unresolved entry. Test render
rectangles across state transitions and renderer-bin integration. Select either
a custom NVMM-accepting renderer or the stock GstGL metadata protocol, defining
GL context/thread ownership, texture/EGL-image plane and orientation metadata,
`GstGLSyncMeta`/equivalent callbacks, parent retention through
`free_gl`/presentation, and allocation negotiation. A custom renderer supplies
equivalent release/renegotiation behavior. Applications requiring `memory:NVMM`
receive the AMD allocator/caps implementation and decodebin/autoplug tests.

Create separate `nvjpegdec`, `nvimagedec`, `nvimageenc`, and `nvjpegenc`
coding-process, format/rank, and ownership contracts, including the legacy
encoder's I420/RGB inputs and I420-only `OutputGray`. Make sampling tests per
factory/platform: baseline-probe 4:2:2 and 4:4:0 for `nvimagedec` on NVIDIA and
leave unproven modes open rather than generalizing Jetson/library support.
Parse and validate SOF dimensions/sampling for every image
before output-state equality decisions, retire old pools only after leases
drain, and drop or error on header/decode failure without publishing stale or
uninitialized pixels. Define pooled and downstream-allocation ownership,
parser/autoplug behavior, and actual-length encode output. Use rocJPEG for
supported baseline inputs and a validated libjpeg-turbo decode fallback for
progressive/gray and other accepted inputs unsupported in hardware; unresolved
formats remain open parity entries. Use synchronous `rocJpegDecode`/
`rocJpegDecodeBatched` initially. If asynchronous rocJPEG is enabled, each
handle follows `idle → submitted → syncing → idle` with exactly one pending
operation; a second same-handle submission before matching sync is rejected,
and parallel slots use independent handles with stable submission records.
`rocJpegDecodeSync` receives the identical `RocJpegImage*` and batched sync
receives the identical destination array and batch size; descriptors and
channel buffers remain unchanged and allocated until matching sync returns.
No pool-slot reuse, reconfiguration, handle destruction, or HIP publication
occurs before that CPU-blocking sync because these APIs accept no caller HIP
stream. Test multiple outstanding slots, dynamic resolution, teardown with
pending decodes, and submission/sync failure settlement. Both host JPEG decode
and encode use per-operation libjpeg `setjmp` recovery with an error manager
and C++-safe RAII cleanup; default fatal-error process termination is
prohibited. Test malformed streams at every adapter, not only `NvDsObjEnc`.
JPEG encode uses explicit HIP color conversion plus libjpeg-turbo host encode.
Query rocJPEG
capability masks and
cover grayscale, quality/distortion, 4:4:4, 4:2:2, 4:2:0, both 4:4:0 luma
layouts, progressive/gray fallback, restart markers, malformed streams, and
dynamic resolution. Test every `idct-method` disposition, downstream allocation
with `needs-pool=0`, and `encoded-size` with undersized, exact, and sufficient
buffers without stale-pixel publication. Host decode performs RGB/pitch
conversion and canonical-pool upload with negotiated
timestamps, leases, and host-staging reporting before producing NVMM RGB. Assign
the asynchronous public `NvDsObjEnc*` API an explicit owner and test crop/scale,
metadata, quality, concurrent submissions, finish, and destruction with queued
work. Report host stages and never count them as zero-copy hardware JPEG.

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
them. PR2D explicitly owns the neutral `gl_cuda_utils` replacement and builds
`libnvds_3d_glprocess.so` with ROCm-only headers. Its exit tests register, map,
and unmap GL textures and vertex buffers, render round trips, alternate HIP/GL
writers, and destroy during active work. PR2D also ports `src/utils/ds3d/gst`
and builds `libnvdsgst_3d_gst.so`, recorded as prerequisites of `gst-nvmsgconv`
and PR9's type-6 messaging tests; PR10 contains consumers and remaining DS3D
components. PR2D also supplies a source-built AMD `libnvds_nmos` before
PR9, with exported-API, IS-04/IS-05, SDP, callback, and teardown tests. PR5/PR6
own `nvds_dependencies_version_print()`, reporting the selected ROCm, MIGraphX,
codec, and image dependencies without loading CUDA, cuDNN, or TensorRT and with
NVIDIA-absent tests. Each component receives model provenance, external SDK and
hardware requirements, an AMD dependency closure, and an end-to-end test.
AutoMagicCalib additionally
requires a source implementation of its portable calibration microservice and
algorithms on ROCm, with REST/schema compatibility and pinned calibration,
reprojection, and trajectory accuracy thresholds; its proprietary UI is audited
separately. No component disappears silently from the AMD build summary or is
counted through a stub.

## 7. Python, applications, packaging, and containers

- Build `pyservicemaker` against the selected backend and run its existing test
  suite plus AMD buffer/tensor interoperability tests in a backend-specific
  Python environment with a matching RPATH.
- Every tensor acquires an owning C++ control block at creation, before DLPack
  export, retaining its parent `GstBuffer`, batch metadata, and inference
  output-pool lease as applicable. Propagate an owning `Buffer` through metadata
  probes, `Buffer.extract()`, inference-layer getters, and preprocess tensor
  getters, snapshotting descriptor fields needed after metadata destruction.
  Acquire the parent control block when metadata is vended and propagate it
  through iterators, casts, tensor getters, and array views. NumPy arrays return
  an owning base capsule or a copy, with escape tests after callback wrappers,
  the original `Buffer`, and pipeline destruction. Define standalone and
  attached mask ownership explicitly. A standalone `osd.Mask` owns a GLib/RAII
  buffer; assignment validates dtype, rank, dimensions, strides, and byte
  extent, then deep-copies values. Attaching to `NvDsObjectMeta` deep-copies or
  transfers that ownership exactly once, never through a shallow pointer
  setter, and pool release frees only metadata-owned storage. Reassignment
  releases the previous owner exactly once and COW preserves independent
  ownership. Test standalone destruction, reassignment, immediate NumPy-source
  destruction, attachment, OSD use, metadata recycling/COW, and pipeline
  destruction. The control block persists
  until capsule destruction and consumer-stream completion. Distinguish
  unconsumed-capsule destruction, consumed-tensor deleter invocation, and
  consumer-read completion: require verified consumer deleter semantics, a
  deleter-time tail event/wait only for a bounded verified consumer-stream set
  with defined stream lifetime. Later consumer streams are not reported by
  DLPack, so otherwise require an owning copy, consumer-specific completion
  guarantee, or conservative correct-device/all-stream drain before lease
  release, with an A→B delayed-read/destruction/pool-overwrite test. Tensor
  metadata gains equivalent acquire/complete
  operations. Test delayed consumer reads after final metadata/capsule
  destruction before allowing pool reuse, plus consumption after callback return
  and after destroying the original `Buffer` and pipeline.
- Pin DLPack 1.2 or newer in PR1, replacing the repository's 0.8 dependency
  and invalidating its old stage state. Implement `kDLROCM`/`kDLROCMHost`,
  accurate CPU reporting, negotiated `max_version`/`dl_device`/`copy`, and
  versioned capsules with compile-time checks for both legacy and versioned
  structures before PR11. Complete D2H copies before CPU/`kDLROCMHost` capsule
  or NumPy publication; a stream-ordered device handoff alone cannot expose
  host bytes. Export `kDLROCMHost` only after positive consumer-support probes.
  Where accepted, publish a negotiated `kDLCPU` view or owning CPU copy;
  CuPy-ROCm host ingestion uses NumPy-mediated transfer. Test no-argument
  PyTorch and explicit CuPy host imports, or leave unsupported exchanges
  explicitly open. Require `used_dltensor` and `used_dltensor_versioned`
  ownership
  transfer and exactly-once deleter invocation with correct GIL/finalization
  handling; explicitly reject unsupported copy/device requests. Support legacy
  null-stride canonicalization and DLPack 1.2+ materialized nonscalar strides.
  Legacy capsules are limited to mutable tensors and cannot communicate
  `IS_COPIED` or read-only flags; requests needing those guarantees require a
  versioned capsule and are rejected for legacy consumers. Enforce versioned
  `IS_COPIED` and read-only flags with separate negotiation tests. On versioned
  import, validate `version.major` before touching `dl_tensor`; on an
  incompatible major, invoke only the deleter. Reject unsupported dtype codes
  and flag bits, including padded versus packed sub-byte formats, before
  pointer or extent use. Test incompatible versions and packed/padded FP4/FP6.
  Validate lanes, bits, dimensions, strides,
  byte offsets, and overflow, and reject negative strides unless explicitly
  supported. Standardize DLPack strides as elements and perform checked
  element-size conversion at NumPy/HIP copy boundaries. Map stable HIP/PCI
  identity to consumer ordinals, require compatible visibility mappings, and
  reject ambiguous zero-copy exchanges. Preserve complete `DLDataType`
  code/bits/lanes, including boolean; define scalar product identity,
  zero-dimension size, null-data/rank guards, and RAII or matched `delete[]`
  capsule storage, with scalar, empty, overflow, cross-version ownership/deleter,
  and finalization tests. Add a backend-neutral `stream=` argument and propagate
  it through `as_tensor`, clone/wrap, inference, and consumer operations.
  Define `stream=None` as synchronization with the correctly identified consumer
  default stream, or conservatively drain producer work before publication;
  distinguish HIP legacy and per-thread default streams. Test no-argument
  `from_dlpack`, clone, and wrap after delayed nondefault-stream writes. Validate
  and publish through borrowed pointers, releasing only after successful commit
  with rollback on every failure. `wrap()` transfers or shares the same lease
  with the `GstBuffer` while preserving outstanding capsules; test
  export→wrap/wrap→export and initialization failures. Define legacy/versioned
  capsule names, flags/deleters, and checked `data + byte_offset`.
  Inventory every DLPack exchange in `deepstream_libraries` and Inference Builder,
  including decoupled Triton responses, and use explicit stream handoff or owning
  copies where leases cannot be retained. Import passes the actual consumer HIP
  stream and orders DeepStream reads after producer writes; export makes pending
  writes visible on the caller's consumer stream before return. Test delayed-kernel races in both
  directions, nondefault streams, noncontiguous tensors, early producer
  destruction, and nonidentity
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
  explicit stream and pointer tests. Inventory every `AppCAI`/`AppFrame.cuda()`
  and other CAI producer/consumer and probe exact pinned torch-rocm, CuPy-ROCm,
  TensorFlow, and native consumers for ownership, strides, devices, streams, and
  destruction. Provide native HIP compatibility or leave affected workflows
  unresolved. Define compatibility shims for every portable public interface. Add a
  pinned AMD TensorFlow path or leave that entry unresolved, and replace Nsight
  Systems/`nvidia-smi` paths with ROCprofiler/ROCtx and AMD SMI equivalents.
  Add pinned Triton-client and VPF/PytorchNvCodec dispositions and ledger
  prerequisites, including AMD replacements or unresolved entries. Define
  whether the portable protocol client is permitted in the NVIDIA-package-absent
  environment. Add ordinary/streaming/benchmark/cancellation/unload tests that
  require response threads to drain and FINAL to settle exactly once before
  finalization. Run complete existing test/benchmark matrices with NVIDIA Python packages
  absent. Generate backend-specific README, license, and dependency metadata
  before wheel builds and audit wheel contents for NVIDIA EULA references;
  inseparable payloads are `blocked-external`. Backend-qualify wheel output
  roots and PEP 440 local versions for both `deepstream_libraries` and
  `pyservicemaker` while retaining import namespace. Single-source each wheel's
  version through package metadata and `__version__`, preserve Python ABI/platform
  tags, and prove successive CUDA/AMD builds preserve distinct wheels with correct
  backend-linked RPATHs. The offline wheelhouse binds each project to an audited
  manifest wheel and physical cache URI/path/digest. A digest-pinned `packaging`
  25.0 parser recursively resolves requirements, extras/markers, version
  specifiers, dist-info identity, filename tags, and host-compatible platform
  tags; missing or cyclic dependencies fail. Wheelhouse native members use the
  same ELF closure as installed wheels, never a separate unaudited channel.
  Every third-party wheelhouse declaration carries a `source_lock` into the
  independently verified source mirrors and a `source_callsite` whose typed
  resolver value equals the wheel URI; packaged artifact provenance must match
  that lock and callsite. Declared third-party wheels carry their own reviewed native identity and do
  not require DeepStream backend notes, symbols, or backend local versions;
  valid stock upstream pure/native versions are preserved. Apply backend-qualified output roots and first-party PEP 440
  local versions, single-sourced version, ABI/platform tags, RPATHs, and
  install/remove/coexistence tests to `pyds`, built from an immutable source
  revision. PR0A selects and license-clears the PyDS repository URL and exact
  commit; PR1 inventories its recursive sources and produces digest-locked
  offline mirrors before PR12, without relying on a preexisting image checkout.
  PR0A probes client interoperability; PR1 pins and builds the common
  ROCm Python/HIP binding stack consumed by PR10–PR12, including torch-rocm,
  CuPy-ROCm, and explicit `pycuda`/`cuda-python` dispositions. Declare PyYAML
  as a `pyservicemaker` runtime dependency and include it in the offline
  wheelhouse/package dependencies. Pin and license-clear `zstandard` for OCI
  evidence inspection and Docker archive adaptation, and include it in the
  offline tooling wheelhouse. Pin and license-clear compatible PyAV,
  FFmpeg, and codec packages for `deepstream_libraries`, or mark affected
  workflows blocked; validate imports and media execution in the released
  offline image. Each consumer runs with NVIDIA Python packages absent.
- Add ROCm backend templates and schema/docs/tests to Inference Builder when its
  generated pipelines select inference or GPU media operations. Make base-image,
  dependency, parser-build, device-exposure, and test-runner configuration
  backend-aware; AMD containers use `/dev/kfd` and `/dev/dri` without NVIDIA
  container tooling. Parameterize generated artifact names and warmup by
  backend, with explicit dispositions for `deepstream/*`, `triton/*`, `pytorch`,
  `polygraphy`, `vllm`, and `tensorrtllm*`. AMD compiles ONNX or loads a
  validated MIGraphX cache and never generates `.engine` files or runs TensorRT
  warmup. Full-flow `--test-case '*'` expands an AMD-specific manifest with
  MIGraphX equivalents and early expected-rejection cases for unsupported
  TensorRT selections, without model downloads, engine generation, or container
  startup. Bind every omitted case to its ledger disposition.
- Update sample/reference/TAO applications and their configs to select portable
  AMD elements and models automatically while retaining explicit overrides.
- Split NVIDIA runtime assets from portable sample data. Add ROCm dependency
  checks, AMD package metadata, install/uninstall logic, and an AMD Docker build
  with `/dev/dri` and `/dev/kfd` device setup. Use a clean AMD staging manifest
  rather than copying an NVIDIA install tree or its prebuilt Sparse4D libraries.
  Container inventory separates Dockerfile definitions, external bases, stage
  aliases, and produced images; only produced images require execution. Parse
  `FROM` flags, ARG defaults, and stages. Each produced-image record binds its
  canonical context archive and reviewed payload licenses, resolved base, OCI
  index/manifest/config descriptors, every layer and uncompressed diff ID,
  final rootfs/whiteouts/links, and native ELF closure. Every final regular file
  or hardlink requires reviewed package or base provenance, including non-ELF
  payloads. Bind each hardlink to
  the target content at its operation position, rejecting targets absent at that
  point and never rebinding to a later replacement. Execution carries the
  selected manifest/config digests and package digest, and its argv and
  environment match the OCI config. Retain each container through startup or
  post-exit inspection, verify network, mount, capability, privilege, and AMD
  device confinement, then remove it through a successful execution record
  parented to the container launch; missing inspection or cleanup evidence fails.
  Non-scratch bases resolve to physical OCI layouts rather than mutable tags.
  Bind the source reference digest separately from the resolved manifest digest,
  select the external base of the final Dockerfile stage, and pass the resolved
  digest as a mandatory selection constraint during base inspection. Scratch
  bases have no base layout and an empty base payload.
  Recursively resolve nested OCI indexes with inherited platform and annotation
  metadata, and support tar, gzip, bzip2, xz, and zstd layers through a pinned
  decoder. Docker archive adaptation must reuse the same validated descriptor,
  rootfs, and diff-ID inspection rather than a separate flat-index loader.
  Native and hybrid Docker `save` archives require one selected image entry and
  an exact repository tag or immutable config ID, with duplicate or non-regular
  members rejected. Normalization preserves and validates the selected
  `org.deepstream.image.id` annotation alongside the image reference.
  Compare the Docker config bytes, ordered uncompressed layers, diff IDs, and
  any `LayerSources` descriptors with the selected OCI manifest. Preserve the
  actual OCI manifest identity rather than replacing it with a synthetic
  serialization. Omit only verified legacy Docker config/manifest or declared
  uncompressed-layer compatibility blobs from the normalized layout, recording
  their identities and rejecting other unreferenced content. Legacy Docker
  `id`/`parent` links must resolve without cycles and form exactly one ancestry
  chain for the selected compatibility image, whose creation time and runtime
  configuration must match the selected OCI config. A selected parentless
  compatibility config is valid only for a single-layer image; unrelated
  parentless configs and every unrelated chain fail. Empty intermediate configs use
  `legacy-docker-empty-config`; the parentless empty scratch config has no runtime
  `config` or `architecture`, is accepted only as a referenced parent of a
  validated legacy child, and is recorded as `legacy-docker-scratch-config`.
  Preserve the selected OCI manifest/config/diff IDs and payload during sealed
  external `COPY --from` and `RUN --mount from=` builds. For a single-image
  hybrid archive whose OCI descriptor omits `platform`, infer linux/amd64 from
  the already matched Docker config and retain the original index digest and
  normalization decision. Revalidating an execution also normalizes the original
  archive independently; a rerun replaces derived outputs only when the prior
  runtime record proves ownership by the same execution ID.
- Exclude NVIDIA release assets from AMD builds under DeepStream Supplement
  §3II. Before using any other asset, record its provenance, AMD-use and
  redistribution permission, and license. Ship an AMD package license plus
  third-party notices. Openly licensed replacement streams/models can test
  generic pipeline operation, but exact source4/model parity remains externally
  blocked until NVIDIA grants separate permission or the identical assets are
  available under AMD-compatible terms. Do not publish benchmark or competitive
  analysis results restricted by Supplement §3I without written permission.
  Validate packages on a fresh host with no NVIDIA artifact bundle, installation
  tree, or `LicenseAgreement.pdf` dependency. Mark the existing EULA-bearing
  `deepstream_libraries` wheel `blocked-external` in PR0A pending written
  AMD-use/redistribution clearance. Grant signatures verify against an exact
  issuer/fingerprint pair in the independent baseline catalog, never a trust
  anchor nominated only by the populated ledger. Docker contexts use a ledger-cleared file
  allowlist with revision, digest, license, and redistribution status; external
  DSOs are source-built or separately cleared, the entrypoint is AMD-specific,
  and unclassified/NVIDIA-license payloads fail image-content tests.
- Backend-qualify package names, payload roots, convenience symlinks, tarballs,
  Makefile globs, and conflict metadata while preserving existing NVIDIA
  names/roots/aliases or specifying legacy aliases, Debian
  `Provides`/`Replaces`/`Conflicts`, and root migration. Produce and physically
  validate an all-in-one DEB, a split DEB set, and a tarball for each backend;
  each group independently covers the complete install manifest. Parse every
  Debian `ar` member, control member/field, maintainer script, payload file, and
  link. Require unique Package/Version/Architecture identities and exact
  Depends/Conflicts/Provides/Replaces/Breaks/Pre-Depends metadata. Each split
  covers its own external dependencies with acyclic sibling edges. Compare file,
  executable, symlink, and explicit empty-directory entries, modes, normalized
  root ownership, and privilege bits against the physical install; maintainer
  scripts must be executable. AMD packages cannot conflict with or replace
  NVIDIA-owned binary/sample
  assets; all-in-one and split-package tests use `dpkg -S` assertions. AMD installs use exact
  backend-specific packaged config bytes with root-relative paths and portable
  models; upstream unmodified configs are reserved for CUDA regression. Assert
  opened resource paths, mapped DSOs, and backend notes during coexistence tests. Produce separate launch environments, GStreamer
  registries, and Python environments. AMD system integration does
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
| 0 | This architecture, parity plan, and machine-readable ledger schema | Two independent Kimi max-effort design reviews reach no findings; PR0A populates the schema and PR1 completes its dependency graph. |
| 0A | Preliminary openly licensed model inventory; VA/HIP/GL, MIGraphX, RPP, rocDecode, and Triton C-API spikes; capability manifest | Create inventory before tests and use no NVIDIA release assets; canonical-pool import, codec and display round trips; every inventoried model compiled by shape/precision with static-graph/untraced-profiler inspection; RPP fit; Triton ABI proof; go/no-go and license decisions. |
| 1 | Full independent baseline/behavior/PR inventory, backend build rules, isolated staging and offline dependency producer, component ledger, trusted loader/launcher/Python bootstrap and registry/scanner gate, common ROCm Python binding stack, cleared AMD sample bundle, offline RTP-manager staging, test harness | Reconcile every baseline source; assign `owner_pr`, `depends_on`, platform, assets, and validation status to every entry and reject unowned portable entries; clean CUDA regression; backend-state isolation; backend notes, trusted launcher/preflight/bootstrap, registry/scanner and child-state gating, constructor/TOCTOU fixtures; immutable dependency/input lock, online prefetch and confined `DEPS_ROOT` builder with cache/wheelhouse/OCI variables, proven by clean-room offline rebuild; DLPack 1.2+ and pinned ROCm torch/CuPy/HIP bindings; digest-locked installable AMD streams/models/labels/configs with license evidence and equivalent four-stream source4 workload before PR9; patched RTP-manager/RTSP/video-parser EOS/slow-input/deletion/parser tests; enforced JUnit/digest runner; NVIDIA conformance vectors. |
| 2A | GPU runtime, device/stream/event/memory abstractions | CUDA/HIP unit tests, callbacks, textures/arrays/GL/IPC dispositions, managed-memory and peer probes, backend ELF tags, no NVIDIA dependencies. |
| 2B | `NvBufSurface`, external descriptors, distinct pools, NVMM/GstMemory bridge | Entry-point/memType tables, synthetic/shallow-view and lifetime tests, caps tests with an unmodified vendor-neutral fixture, canonical-pool and 10k import/release tests. |
| 2C | `NvBufSurfTransform`, conversion, composite, session semantics | NVIDIA conformance comparison, every format×operation×filter disposition, async/sync and thread-local tests, numerical golden images. |
| 2D | Shared audio and vendor-neutral DS3D base prerequisites, AMD NMOS, and neutral telemetry/profiling | AMD `libnvdsgst_audio`, `libnvds_audiotransform`, source-built `libnvds_nmos`, DS3D common/GL/GStreamer base artifacts, `libnvdsgst_3d_gst.so`, and `gl_cuda_utils` replacement without inference/Triton consumers, GL texture/vertex-buffer map/render/lifetime tests, AMD SMI/ROCtx and NVML/NVTX replacement implementations over PR2A, and dependency closure before PR4/PR5/Service Maker. |
| 3 | VA-API codecs, display, JPEG, NVMM/caps/autoplug adapters | Codec round trips, property/caps/timestamp/dynamic-source tests, windowed/headless display, JPEG quality/sampling, allocation-identity proof for zero-copy decode-to-transform. |
| 4 | Core image/stream operations, both mux implementations, demux, convert, tiler, blender, `src/3rdparty/gst-nvunixfd`, IPC/UCX | Per-format golden-image tests, batching/caps/metadata tests, multi-stream stress, two-process FD/fence tests, supported two-host ROCm UCX tests after PR2A–PR2D. |
| 5 | Engine-neutral inference/public-header refactor, inference-specific input conversion/preprocess runtime, and MIGraphX backend | AMD-only header/parser builds; TensorRT regression; bounded-cache, dynamic-output, partial-batch, FP32/FP16/INT8, static-graph/untraced-profiler, async, concurrency, and custom-parser tests. |
| 6 | Shared/plugin HIP image kernels, pre/postprocess plugins, OSD, segmentation, dewarp, templates | Kernel parity suites and end-to-end visual/tensor comparisons, including the ported `dsexample` integration workload. |
| 7 | Trackers, ReID, analytics, Mode A inference evaluation, AMD SMI integration | Tracker MOTA/IDF1/HOTA/ID-switch and ReID embedding/Rank-1 tests on identical datasets/aggregation, ROCm math coverage, REST/monitoring integration over PR2D, multi-stream tracking pipeline. Triton-specific model mux and Mode B evaluation/promotion wait for PR9A after both PR8 and PR9. PR7's base tracker artifact remains independent of SAM2; the SAM2 Segmenter implementation is a separately owned PR10 DSO, with the MaskTracker reference application and integration tests assigned to PR10. |
| 8 | Triton server/client, gRPC, shared-memory transports, portable repositories, ensembles | Actual in-process/remote/simple/stateful AMD executions, verified model/version replacement, custom processors, transport-copy, ordering, teardown, and full dependency-closure tests. Specialized repositories wait for PR10. |
| 9 | Source4 and every assigned core sample/reference application, including `deepstream-test5` | Source4 four-stream decode/inference/tracker/secondary-inference/tiled-output sanity plus every applicable core-app test with newly installed AMD binaries and AMD-compatible assets; exact NVIDIA source4/model entries stay externally blocked. |
| 9A | Model mux and Mode B evaluation/promotion | Depends on both PR8 Triton and PR9 `deepstream-test5`; replace `trtexec` setup with digest-pinned AMD model fixtures and pass the complete model-mux functional harness before Mode B promotion. |
| 10 | Audio/specialized video, DS3D, optical-flow, native vision prerequisites, Sparse4D, remaining `src/3rdparty`, `gst-nvdsudp`, specialized Triton repositories, native vLLM/TAO prerequisites, AutoMagicCalib, separately owned SAM2 Segmenter DSO and MaskTracker application, YOLO tools, host provisioning, external submodules, custom models | Component-specific prerequisites and AMD end-to-end tests; every portable entry has an owner and complete disposition without stubs. |
| 11 | Service Maker, `pyservicemaker`, and dependent TAO/vLLM applications | Full existing C++/Python audio/DS3D/core and dependent application tests using `DS_ROOT`-resolved AMD fixtures, zero unexpected skips/xfails, ROCm DLPack/stream/lifetime tests, YAML graph parity after all prerequisites. |
| 12 | PyDS bindings/samples and dependent vision workflows, `deepstream_libraries`, and Inference Builder | Complete applicable existing Python test/benchmark matrices with `passed == expected`, full-flow `--test-case '*'`, required skips/codegen-only cases marked unverified, NVIDIA packages absent, and generated AMD containers without NVIDIA tooling. Includes a digest-pinned minimal AMD base-image producer. |
| 13 | Packaging, Docker, install/uninstall, diagnostics, final documentation | Consume PR1's AMD license and reviewed payload manifest; clean fresh-host AMD package/container tests, coexistence/install-order/removal tests, license/provenance audit, CUDA package regression, final parity audit. Intermediate PRs regenerate backend package records so prerequisite passes never depend on PR13. |

Dependencies are sequential where a PR consumes earlier runtime interfaces.
PR2A, PR2B, PR2C, and PR2D are separate worktrees and PRs. PR0A results are
provisional and rerun against PR1's complete baseline. PR1's `depends_on` graph
must be acyclic, and CI verifies every dependency's owner merges before its
consumers. Independent work may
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
6. Merge the PR into the integration branch and remove its worktree. Rebase
   each unmerged feature branch onto the updated integration branch, rerun
   prerequisite validation and final-commit reviews, and fast-forward the
   integration branch only when the reviewed PR branch contains its current tip.

Design review follows the same no-findings gate before PR1 implementation begins.

## 10. Validation strategy

### Per-change validation

- Build affected CUDA and AMD targets from clean worktrees and verify backend-
  fingerprinted objects/state cannot be reused across backend, architecture,
  toolchain, version, or install-root changes.
- Run existing tests plus focused unit/golden/integration tests through a
  machine-enforced result aggregator. Test runners use `set -euo pipefail` or
  equivalent, propagate failures, reject an empty test selection, and bind JUnit
  results to source and installed-artifact digests. Required skips, xfails,
  codegen-only results, and missing assets/bindings are `unverified`; bind ledger
  leaves to expected test IDs and require `passed == expected`. Fix the existing
  Service Maker test script's unconditional-success behavior before relying on it.
- Inspect AMD ELF dependencies and runtime loader paths for accidental CUDA,
  TensorRT, NVIDIA VPI, NVML, or `/opt/nvidia` leakage. Exercise stale registries
  and explicitly configured wrong-backend custom libraries.
- Verify unsupported options fail explicitly and no GPU operation silently falls
  back to host execution.
- Exercise allocation/copy/map/transform/inference destruction under active
  asynchronous work and repeated pipeline construction/teardown.

### Baseline numerical tolerances

PR1 pins evaluation datasets, annotations, sample sizes, IoU/confidence
protocols, and NaN/Inf handling. Passthrough, copies, plane extraction without
conversion, and explicitly lossless transforms require bit-exact active plane
bytes. Color conversion, resizing, codecs, and JPEG instead use their
behavior-specific tolerances below, and every media test names exactly one
comparison policy. Metadata uses
a canonical semantic projection for public fields, timestamps, dimensions,
hierarchy, and contents; pointer/FD relationships are validated separately,
excluding addresses, handle values, padding, and synchronization storage. AMD
pitches/offsets are validated against negotiated alignment rather than required
to equal NVIDIA's numeric layout. Color conversion has separate rounding
rules with at most 1 LSB per channel. Bilinear resize requires PSNR at least
50 dB and absolute error at most 2 on every 8-bit pixel, including every
edge/ROI pixel. Other formats scale that bound by their bit depth.

FP32 tensor outputs use `rtol=1e-4, atol=1e-5`; FP16 uses `rtol=1e-2,
atol=1e-3`. Q/DQ scales and zero points match the manifest exactly; quantized
integer codes differ by at most 1. Dequantized outputs use the tolerance for
their actual output binding datatype, with FP32 outputs using the FP32 bounds.
Built-in calibration scales use `rtol=1e-3`, with separate prequantized and
calibrated reference outputs. Detector mAP and
recall differ by at most 0.5 percentage points overall and per class, classifier
top-1 by 0.1 point overall and per class, segmentation mIoU by 0.5 point overall
and per class, and tracker MOTA/IDF1/HOTA by 1 point with no more than 2%
additional ID switches, computed as `(amd - cuda) / max(1, cuda)`; a zero CUDA
baseline permits zero AMD switches. PR1 binds every frame/sequence to explicit
box, confidence, mask, and trajectory thresholds and fails on missing, empty,
nonfinite, or exception-producing metrics. NaN/Inf classification is reported.
Threshold relaxation requires both reviewers and distributional evidence.
Tensor comparisons use `atol + rtol * |reference|` keyed to the actual output
binding datatype, so FP32 dequantized outputs use FP32 bounds. Image tolerances
distinguish significant from container bits (including P010), define per-plane
scaling, PSNR peak/chroma handling, packed-format unpacking, and separate
floating-point bounds. PR1 rejects every numerical portable leaf lacking
reference assets, oracle, metric, aggregation, tolerance, and NaN/Inf policy:
instance masks use AP/PQ and per-class IoU, ReID uses embedding and Rank-1,
optical flow uses endpoint error, OCR uses CER/WER, DS3D/pose/fusion and
calibration use reprojection/trajectory metrics, and audio/log-mel receives
explicit numerical baselines.
PR1 also pins per-codec/profile/JPEG-quality PSNR/SSIM or plane-error, bitrate,
and VBV tolerances. Independent decoders assert frame order, timestamps,
profile/level, GOP/B-frame/forced-IDR structure, sampling, and restart markers;
file existence or clean process exit is insufficient.

### Full AMD acceptance pass

Run from a clean checkout and isolated install root:

```bash
GPU_VENDOR=amd ROCM_PATH=/path/to/rocm DS_ROOT=/path/to/amd-root \
  DEPS_ROOT=/path/to/amd-deps \
  bash build/build.sh --stage-only --skip-deps --skip-artifacts --package
```

The canonical source4 workload uses the exact installed root configuration and
include bytes: one `source0` declaration with `num-sources=4`, PGIE, two SGIE
branches, tracker, and tiled output. Require enabled `source0` type 3 with four
sources, four-wide 1920x1080 muxing, GIE IDs 1/4/5, the pinned tracker config,
2x2 tiled output, and enabled type-2 `sink0`. Root GIE properties override duplicate
included properties; conflicting includes fail. Engine and tracker libraries are
execution-only physical bindings, while semantic comparison covers the remaining
graph and every stage's structured output/metadata. Removing a source,
inference branch, tracker, or tiled output is a negative acceptance case.

`rocm_acceptance.py` executes a content-addressed production manifest of typed
build/package methods. Every method has exact argv, cwd, sanitized environment,
prerequisites, root, and declared output digests/links, and runs as a separate
child execution. It captures before/after physical root snapshots, permits only
declared new outputs, forbids modification of earlier outputs, and requires
prerequisite terminal timestamps before each dependent start. The production
record binds every method envelope, output, and dependency to its build/package
ledger record, while generator files must be tracked in `evaluation_commit`.
Regular `source_inputs` retain their file-content SHA-256. A sealed directory
source input instead uses a deterministic identity over root mode/UID/GID and
the sorted recursive `snapshot_tree` entries; producer and independent validation
accept the same directory identity. Validation independently derives exact
before/after symlink maps, preserves
preexisting unrelated links, and requires every declared link to be newly
created with the declared target. Complete entries are compared for every
preexisting path: type, digest/target, mode, UID, and GID must be preserved and
directories cannot be removed, except for the current method's declared output
paths. Chmod and empty-directory removal therefore fail independently of the
producer's matching checks. Explicit `compilation`, `auxiliary`, and `package`
method types replace name-based security decisions. Each method records a
digest-bound `strace` activity envelope, including descendant executable
identities and actual read-before-write inputs. Real `strace -f` output may use
bare numeric PIDs or `[pid N]` prefixes; both forms are normalized before
matching complete, unfinished, and resumed syscalls so descendant exec/read/
mutation evidence is complete. An unfinished path-resolving syscall whose
ordering conflicts with a filesystem mutation fails closed; this covers deferred
open/exec/stat operations as well as unfinished mutations. Before spawning a
traced method, the runner seals symlink targets and inode identities plus
non-link directory paths and fully scanned directory coverage for its working
tree, executable/argument paths, target chains, and recursive tool/runtime search locations. Relative search
entries anchor at the execution cwd, and symlinked directory targets are scanned
with device/inode cycle protection without traversing virtual filesystems or
unrelated root/home trees. Enumeration failures in directories the traced UID
can modify fail snapshot creation with the path and OS error, using effective
`os.access(W_OK)` checks on both the directory and its parent; missing paths,
non-directory targets, and stable unmodifiable or excluded subtrees do not.
Pathname metadata operations follow or preserve the
final symlink according to their syscall flags; a trailing slash or `/.` forces
directory-link traversal even with `O_NOFOLLOW`. `linkat(AT_SYMLINK_FOLLOW)`
charges the source target, and `openat2` honors `RESOLVE_IN_ROOT` and
`RESOLVE_BENEATH`, rejects disabled symlink/magic-link traversal, and fails
closed for `RESOLVE_NO_XDEV` without mount evidence. Replay across confined mount
layouts uses that sealed state rather than the replay host's links. Fully scanned
directories preserve regular-file state even when the replay host exposes a
symlink at that path, while traced link mutations still take effect. Replay never
infers historical targets from final filesystem links; unknown live links outside
sealed coverage fail closed. Components resolve in kernel order, following an
intermediate symlink before applying `..`, and same-inode symlink hard-link
renames preserve both names. Process creation carries cwd
ancestry across `fork`/`vfork`/`clone`/`clone3`; `CLONE_FS` shares subsequent
cwd changes, other children receive a copy, and unknown relative ancestry fails
closed. Actual `exit`/`exit_group`, fatal records such as
`--- SIGSEGV ... ---`, and `+++ killed by SIGSEGV ... +++` mark retirement
without changing earlier state; nonfatal signal-delivery records do not. A later
clone-based PID reuse resets executable, cwd, and descriptor state and inherits
it from the new parent. Pending process creation captures inheritance,
with the candidate child bound to the exact PID returned by clone; an unrelated
or exited PID cannot use another process's pending clone for ancestry, cwd, or
descriptors. A child that has already exited when its clone resumes remains retired;
later activity requires new process-creation evidence. Unambiguous pending process creation captures inheritance, with immutable
snapshots for non-sharing children that are rebased across directory renames.
An interleaved mutation of a cwd or descriptor table that a pending non-sharing
process creation may copy fails closed when the mutating process shares that
source state. Relationship-aware guards include pending exec's pre-unshare table
while allowing unrelated private state, including a `vfork` parent closing its
own descriptors during the child's exec. Exec and close-range unshare separate tables at syscall entry and restore the
pre-attempt state on failure without erasing earlier separation. Descriptor-only syscalls are traced
explicitly, and inherited standard I/O descriptors have recorded evidence paths.
`fchdir` updates the shared
`CLONE_FS` cwd and establishes directory state; generic `unshare`, including
`CLONE_NEWNS` and `CLONE_NEWUSER`, separates cwd and descriptor state.
`close_range` applies range closing, unshare, and
close-on-exec behavior, while descriptor xattr and other mutations resolve
through the same table. `futimens` and `futimes` timestamp mutations are captured
through their emitted `utimensat` entries and resolved through that table.
`futimesat` follows the final symlink and records pathname timestamp mutations.
`access`/`faccessat`/`faccessat2` record metadata dependencies on followed targets
unless `AT_SYMLINK_NOFOLLOW` is present, while `readlink`/`readlinkat` preserve the
final link and use their supplied dirfd. `stat`/`statx` and descriptor `fstat`
record directory metadata in `directory_metadata_inputs`, separate from content
reads. Behavior-input reconciliation excludes implicit ancestor directories of
actual activity and non-directory metadata, stdout/stderr evidence streams,
runtime search paths, and directories whose descriptors perform
`getdents`/`getdents64` enumeration. Producer and independent validation apply
this same filter, including archive-package evidence round trips. Explicit
directory `stat`/`statx`/`fstat` evidence remains a required behavior input
across a later non-enumerating `O_DIRECTORY` open.
`install-assets` and `native-finalize` require declared behavior-relevant
directory metadata and reject undeclared directory-derived mode changes;
descriptor mutations clear any provisional enumeration classification.
Empty-path `readlinkat` instead charges
the returned target relative to the link's parent, including directory targets.
`execveat` with an empty path executes the descriptor's file and rejects unknown
or directory descriptors. Redundant procfs slash spellings are canonicalized.
Executable procfs links follow exec history at their exact trace position and
validate returned targets against that state; access/stat without known history
fails closed. Unknown successful
pathname operations fail closed; `getcwd` only reports the already tracked process cwd.
Successful closes related to an unfinished open are
applied when that open resumes, even for previously unknown descriptors, so a
closed result cannot be revived for `fchdir` or descriptor mutations and later
reuse still works. Descriptor generations prevent a resumed old close from
removing a descriptor already reused by another thread. Two successful closes
of one generation without an intervening open are rejected, while an intervening
open allows the later close to retire the reused generation. Duplicate open and
replacement ambiguities still fail closed. Unfinished descriptor mutations and
exec activity with ambiguous resume ordering fail closed. Descriptor tables are copied across
process creation and
shared for `CLONE_FILES`; successful exec unshares that table before close-on-exec
handling. `dup`/`dup2`/`dup3`, descriptor duplication `fcntl`, `close`, and
`O_CLOEXEC`/`FD_CLOEXEC` close-on-exec transitions update that state. Syscall
argument splitting respects quoted commas and nested structures. Content
reads are distinct from metadata-only `stat` dependencies. Compiler dependency
semantics are unchanged, while `install-assets` and `native-finalize` reconcile
every behavior-relevant observed metadata input, including inline `stat()` consumers and
`chmod --reference` or abbreviated `--ref` forms; declared metadata inputs pass
and undeclared ones fail. Non-truncating `O_CREAT` opens retain preexisting
content as a potential input; bare `O_EXCL` has no creation semantics, `creat()`
has implicit write/create/truncate flags, and new non-truncating outputs require
an empty before-snapshot identity. `renameat`/`renameat2`/`linkat` resolve each
operand with its own dirfd, `symlinkat` uses its destination dirfd, and
`execveat` resolves its executable with the supplied dirfd. Descriptor-based
`fchmod`, `fchown`, `ftruncate`, and `futimens` mutations resolve through the
observed descriptor table or fail closed. Mutation handling resolves parent
directories while preserving the final symlink, link, rename, or metadata
operand rather than rebinding the mutation to its target. Symlink creation,
rename, link, and deletion update a syscall-time path-state map, so replacing a
parent symlink cannot rebind an earlier outside-root write to the declared root.
Directory renames move recorded symlink subtrees and rebase live cwd/descriptor
locations; exchanged names swap both subtrees, while locations invalidated by
replacement fail closed.
Every traced write and metadata mutation, including chmod, rename, unlink, and root-directory
metadata, is confined to the declared root using its syscall-time lexical path.
Authorization never rebinds a historical path through the final filesystem or a
later symlink. The sole external exemption is a direct `/tmp`
child whose successful `O_CREAT|O_EXCL` open proves method ownership and which
is absent, including as a symlink, before method completion. Auxiliary methods
declare a positive operation
(`native-finalize`, `wheel-build`, `install-assets`, `link-assets`, `metadata`,
or `archive-package`) and reconcile the same actual input closure;
link/metadata-only methods may have no file inputs. Shell command substitution
is rejected, including `$(` forms obfuscated by backslash-newline inside double
quotes in both producer and independent validation. Only unquoted `&&` separates auxiliary commands; pipelines,
`||`, background/control operators, redirections, and unquoted newlines fail in
both the producer and independent validator, while quoted operators and
backslash-newline continuations remain valid. Installation Python must remain
inline `-c` code. Every descendant executable must belong to the declared
operation or the compiler's assembler/linker frontend chain, with a resolved
physical ELF identity and allowlisted digest. Only the already authenticated
root executable is exempt from that per-descendant check; auxiliary tools and
NVCC host compilers require the same physical ELF and allowlist-digest proof.
Versioned Clang frontends and the LLVM/HIP offload chain, including
`llvm-offload-binary`, `clang-linker-wrapper`, and `clang-offload-bundler`, are
recognized only with those same physical and digest checks. Explicitly selected
tools such as `STRIP` receive the same checks. Basename-only
helpers and out-of-tree scripts
named `as` cannot smuggle another driver into the build.
Every compilation executes a physical ELF compiler directly without an
interpreter/wrapper, emits a fresh dependency file, and reconciles actual
compiler/link inputs with canonical tracked, gitlink, sealed dependency,
reviewed object, or prior-production sources. Driver and linker-owned response
files are recursively expanded with cycle checks, and direct or bare objects,
archives, linker scripts, specs, and `-l`/`-L`/`-Wl`/`-Xlinker` selections are
matched to observed reads. Decoy declarations, hidden static objects/archives,
unlisted auxiliary compilers, and renamed compilation methods fail. Tracked
native-wheel builders retain their real direct-compiler path, including
generated temporary sources and the full assembler/linker descendant chain. A no-op driver with pre-materialized artifacts or an unchanged preexisting declared symlink fails. The confined driver uses
a separately built tools image containing its Python/compiler toolchain, with
repository paths mapped explicitly between container and host for validation.

Full parity requires a typed `acceptance_run` record containing this exact
driver/options, the clean repository root and commit/tree digests, newly empty
`DS_ROOT` and package-staging proof, and the sealed, populated `DEPS_ROOT`
identity produced by a prior dependency-production run that began with an empty
sysroot. Record that dependency-production-to-acceptance transition explicitly.
Also include offline-cache and host-allowlist digests, failure shims,
topological schedule, package/runtime closure digests, and container build/test
records. Every build record references that acceptance run and its source tree.
`rocm_execution.py` emits a separate schema-3 invocation and terminal envelope
for the driver and every child, including exact argv/environment, parent
execution, monotonic/wall timestamps, raw stdout/stderr, and final status. It
copies each opened executable into a write/grow/shrink/seal-locked memfd,
hashes the sealed bytes on readback, and executes only that inherited
descriptor. The original logical argv and environment remain distinct from
the actual sealed-descriptor launch. No `LD_LIBRARY_PATH` is synthesized:
origin-sensitive ELFs instead restore their original `/proc/self/exe` result,
preserving transitive RPATH/RUNPATH scope and child-exec behavior. Both
`$ORIGIN` and `${ORIGIN}` are recognized. Shebang scripts seal each script and
interpreter, record the final effective ELF interpreter as the process image,
and preserve the selected exec pathname spelling in argv. The sealed source's
canonical path and the invoked `exec_path` are independent evidence. Simple
`/usr/bin/env` commands and unquoted `-S <declaration>`,
`--split-string <declaration>`, and `--split-string=<declaration>` forms resolve
and seal the selected runtime; concatenated long-option spellings and
unsupported env options fail before spawn. A sealed `strace` execution
supervisor delays `open`/`openat`/`openat2`, rewrites only an exact
NUL-terminated original script pathname to its sealed memfd before the initial
read, proves a new descriptor with the sealed device/inode, and restores the
original pathname before the interpreter resumes. Complete and
unfinished/resumed trace records independently decode and compare the open
entry pathname, so a sibling such as `/tmp/toolkit/...` cannot match
`/tmp/tool`. After the required sealed read is traced, a supervised handoff
stops the descendants and replaces the delayed tracer with an appended
attached tracer. If the original tracer has already exited, an authenticated
original-tracer completion with a complete trace and workload exit status is
used instead of attaching a replacement. Supervised launches retain strace
terminal status records with `-q`; every traced target exec is delayed long
enough for live identity capture. Bare and `[pid N]` exit records, negative
signal statuses, and optional signal suffixes such as `(core dumped)` are
preserved. Exactly one terminal status is accepted for each authenticated
PID/process generation. Duplicate or conflicting records, including an appended
success after a failure or a second generation reusing that PID, fail instead
of replacing the original status.

Direct AMD profiler execution prepares a second complete sealed image for the
workload following `--`, including its shebang and env-selected runtime chain.
The profiler receives the sealed target descriptor and actual target argv while
its logical argv remains unchanged. Every sealed descriptor is inherited and
recorded. The supervisor authenticates the target's exec-time PID, start ticks,
logical exec spelling, actual argv, and `/proc/<pid>/exe` device, inode, link,
and digest in `workload_exec_observation`; invocation evidence separately
contains `workload_execution_image`. Validation requires the corresponding
successful sealed exec in the trace and, for scripts, a sealed-open redirect on
that same PID. Wrapped-script handoffs remove open delays for profiler imports,
enable them between the wrapped exec and sealed script read, and remove them
again afterward while preserving exec and proc-exe supervision. The bounded
supervision interval is five minutes with process-tree cleanup. Handoff chains,
PIDs, stopped-descendant censuses, argv, workload exit status, and replacement
policy/image observations are mandatory evidence. Wrapped profiling records the
root profiler and wrapped workload as independent PID/start-tick/exit-status
lifecycles. `root_profiler_exec_observation` binds the root PID/start ticks to
its expected logical and actual argv, sealed process image, and a successful
root-descriptor exec on that same PID; substituting a zero-exiting helper or
removing the root exec while retaining its exit fails. An exec-style wrapper
may replace itself with its workload, in which case both sealed exec
observations must bind the same PID/start-tick generation and the single exit
status; a child-process wrapper retains independent PIDs and statuses. The
execution result is
the root profiler's own traced wait status, while the wrapped workload status
remains separate bound evidence. Missing, duplicate, or forged root/workload
exit records fail even when the target succeeds. Redirects cannot replace the
authenticated workload PID during later handoffs. Workload identity comes from
authenticated exec and sealed-read observations rather than racy early child
enumeration. Every unwrapped traced mode, including direct activity tracing,
ORIGIN-only supervision, and scripts, emits `target_process_observation` with
the same sealed exec, PID/start-tick, start, exit observation, and wait-status
binding. Activity identity must name that target PID rather than the tracer.
Terminal, root-profiler, wrapped-workload, and traced-target starts must belong
to the invocation interval and precede their observed exits. The only permitted
slack is `PROCESS_START_TIME_TOLERANCE_NS = 20,000,000` (20 ms), covering
`/proc/uptime`'s centisecond representation, scheduler-tick rounding, and the
separate monotonic read; substantially early starts and start-after-exit
evidence outside that boundary fail. Direct monotonic exit observations receive
no such tolerance: traced-target, root-profiler, and wrapped-workload
`exit_observed_monotonic_ns` must satisfy
`invocation.started_monotonic_ns <= exit_observed_monotonic_ns <= terminal.ended_monotonic_ns`.
The invocation-start boundary itself is valid.
Script-origin `lib`, `share`, `llvm`, and shallow installation-alias snapshots
plus bounded GPU/topology sysfs snapshots keep profiler path replay closed.
This preserves `$0`,
`__file__`, FindBin-style sibling lookup, nested shebangs, and `/usr/bin/env`
descendants while bounding supervision with timeout and process-tree cleanup.
For origin-sensitive ELFs, the memfd link
length equals the original executable pathname length; delayed proc-exe
readlinks restore the original returned bytes without changing the return
length, preserving application-level origin discovery as well as RPATH/RUNPATH
lookup. Activity-v2 evidence uses the same sealed
tracer, `--argv0`, and a successful initial sealed `execve`. Validation
independently reparses digest-verified shebangs and checks source and memfd
identities, launch and inherited-descriptor mappings, execution supervisor redirects,
original-path restoration, and the final activity identity. OCI source paths
are resolved through the invocation's normalized read-only sealed mounts when
the full invocation argv is the in-container command; host-side OCI tooling
keeps host resolution. Bare executable names map every recorded `PATH` candidate
through that same invocation-aware resolver before checking physical identity
or reconstructing the logical exec spelling. Absolute and relative entries and
empty entries (`.`) retain execvp semantics relative to the container working
directory, so host same-name binaries and sibling-prefix mounts cannot supply
the image. `/usr/bin/env` runtime reconstruction uses the same mapping. File
mounts match only their exact target; directory mounts cover descendants, and
the longest canonical target wins over broader mount or explicit path mappings.
A selected mount root is independently rehashed using its file or directory
identity evidence before use, and mount-backed physical copies retain full
source digest, size, device, inode, and mode checks. Host-style production
methods executed in a confined driver use a separate validated mount context:
runtime-probe mounts must match the corresponding driver-image sealed-context
subtrees, and the driver context itself is rehashed before use. Exact host
filesystem identities take precedence when available. Image-delivered copies
use digest, size, and mode relocation because their host device/inode cannot be
shared with the executing image; source device/inode evidence remains required
in the execution record. Explicit mappings such as `/workspace` retain
precedence on equal targets, unsealed roots are not used, and host execution
resolution is unchanged. Descriptor paths are historical
evidence and are never reopened after execution. Unfinished/resumed open and
readlink records are
paired by PID and syscall, with the entry pathname bound to the resumed result.
Dup, dup2, dup3, and `F_DUPFD*` copy the complete sealed-descriptor entry,
including digest, device, inode, descriptor path, and proc link, overriding only
`cloexec`; proc-fd reopens inherit the same metadata. `/proc/<pid>/exe` observations carry device, inode,
link, and digest where available; a different image sampled after a valid
later exec is not a launch mismatch, while any execution-identity error or
tracer mismatch fails. Every child installs a descendant-inherited
no-new-privileges libseccomp filter before exec that returns `EPERM` for all
three io_uring setup/enter/register syscalls. Validation recomputes the exact
architecture-aware policy and library path/digest/version, then requires the
matching child report and mode-2 process status. Both the recorded and expected
logical libseccomp paths pass through the invocation-aware mount resolver before
physical-path comparison. A mounted copy with identical bytes may therefore
have a distinct inode/path, while wrong bytes, wrong mapped targets, policy or
version changes, and incomplete independent OCI loader closure still fail. Host executions and their
`strace` launch environment reject `LD_PRELOAD` and `LD_AUDIT`, so a loader
constructor cannot alter the tracer or its evidence. Each production
method's measured start/end is contained in the driver's monotonic interval,
and every prerequisite terminal precedes its dependents. Every test
resolves nonempty JUnit testcases and raw output. Offline-cache, host-allowlist,
and failure-shim manifests resolve to physical files. Empty-root, network,
package-manager, dependency-transition, and runtime probes contain structured
observations and runner evidence; denial operations must actually fail.
Denial events are parsed from validated execution stdout/stderr and bound by
kind, manager, operation, observed exit, stream, and complete probe coverage.
The host-driver confinement aggregate is loaded, digest-checked, and compared
exactly with the embedded ledger object. Network and package-manager denial
flags are independently recomputed from the confined runs and their parsed
events, and the separate probe documents must name those same execution IDs;
self-declared aggregates or unrelated successful probes cannot establish
confinement. Runtime closure covers ELF, GStreamer plugin, and Python imports with
`DEPS_ROOT` absent. `BUILD_LOG`, `STAGE_STATE_DIR`, and
`PACKAGE_STAGING_ROOT` are external to the checkout.

The populated ledger and generated-file manifest are detached and compared by
content, avoiding commit self-reference. Full parity independently inspects
install trees, real DEB/tar outputs and metadata, wheels and native members,
and complete OCI layouts/config/layers/rootfs/execution identities. Full parity
requires an inspected OCI-confined driver. Both `docker buildx build` and
classic `docker build` are accepted only with `network=none`, `pull=false`, the
recorded definition/context/tag/build arguments, and matching output identity.
Classic saves must start after build completion and create the archive within
the save interval; buildx archives must be fresh within the build interval and
the command must contain exactly `--output type=oci,dest=<recorded archive>`.
Classic builds record `--iidfile`, digest-check its immutable image ID, save by
that ID, and require it to equal the inspected archive config digest; an empty
`RepoTags` list is valid for such an immutable save. Caller-supplied classic
`image_id` values are preserved as `org.deepstream.image.id` through synthetic
and hybrid normalization and are checked during manifest selection; conflicting
annotations fail. Every non-scratch external stage base requires a sealed local
OCI layout and a pre-build `docker image inspect` proving that the daemon's
local config ID and ordered diff IDs equal that layout. Any loader-cache
inspection spawned for that layout is retained in `local_base_inputs` and
`runtime_executions`; validation binds its census record, executable, parent,
source, cache bytes, parsed output, and pre-inspection/build timing so no
unrecorded execution remains. `--pull=false` alone is
not local-base or registry-confinement proof. The same proof covers external
images named by `COPY --from`, `RUN --mount from=`, and active BuildKit `# syntax`
or `// syntax` directives in the initial directive region, including an initial
shebang, BOM, trailing-comment, JSON `{"syntax": "..."}`, and
`// escape`/`// check` forms and `BUILDKIT_SYNTAX` overrides such as
`dockerfile.v0`. Dockerfile instructions
are parsed case-insensitively as logical lines with token-preserving
continuations and quote/arithmetic/parameter/command-substitution-aware heredoc
boundaries. Escape directives apply only in BuildKit's initial directive region
before any blank line, ordinary comment, or builder instruction; an optional
BOM/shebang preserves that region, and late directives remain comments.
Continuations match BuildKit exactly: one unescaped terminal escape
may be followed only by spaces/tabs; repeated escapes and other trailing
whitespace do not absorb the next instruction. Only nested `${` starts increase parameter-brace depth. Delimiters
support escapes, punctuation, parentheses, mixed quoting, literal dollars that
start no expansion, and shell double-quote backslash rules that preserve ordinary
escaped characters. Docker `$$` image-reference expansion resolves to the
selected image. Stage aliases and targets are case-insensitive. ARG defaults are
expanded recursively against arguments in scope at declaration, with unset
variables empty, single-quoted/backslash-escaped dollars preserved literally,
and CLI overrides preserved literally through dependent substitutions,
including when the declaration has a default. External-image operands expand at
their instruction position using only stage-visible arguments. Expansion follows
quoted and empty ARG defaults, the `-`, `:-`, `+`, and `:+` operators,
balanced nested defaults with suffixes, stage-local declarations,
and inherited stage arguments. Every effective buildx builder, including the implicit
default, must return its name and the local `docker` driver from a pre-build
inspection. Validation binds that identity and output, and also matches an
explicit `--builder` argument when supplied. Build records preserve `--target`;
provenance resolves that selected stage and its ancestor chain rather than always
following the Dockerfile's final stage, and validation recomputes and compares
the recorded chain. Source build arguments are preserved separately from the sealed
arguments used for the actual invocation. Build commands are also compared as
complete ordered argv sequences. The buildx sequence is `docker buildx build
--network=none --pull=false --output type=oci,dest=<archive> --tag <image>
--file <sealed-definition-url> --provenance=false --progress=plain [--builder
<name>] [sorted --build-arg <name=value>...]
[--target <stage>] [--platform <platform>] <sealed-context-url>`. The classic sequence is `docker build
--network=none --pull=false --file <sealed-definition-url> --tag <image> --iidfile
<path> [sorted --build-arg <name=value>...]
[--platform <platform>] <sealed-context-url>`. At most one nonempty platform value is accepted and the produced
image remains subject to the linux/amd64 OCI checks. Every additional, missing,
or misordered argument fails, including `--secret`, `--ssh`, `--cache-from`,
`--cache-to`, and every unsealed build context or other unauthenticated input channel.
`RUN --mount` permits only an explicit or default `bind` mount whose `from` is a
proved external image, local stage, or the sealed build context. Persistent
`cache`, `secret`, `ssh`, `tmpfs`, and other mount channels fail before either
Docker build driver executes and during independent validation. `ADD` accepts
only local context sources, including shell, JSON, ARG-expanded, and heredoc
forms; HTTP(S), loopback URLs, Git-style, and every other nonlocal source fail
before either driver executes and during independent validation. `--link`,
`--keep-git-dir`, and `--unpack` are boolean flags and never consume a source;
only value flags such as `--checksum`, `--chmod`, `--chown`, and `--exclude`
consume values, so multiple-source ADDs cannot hide a remote second source.
External `FROM`, `COPY --from`, and `RUN --mount from=` operands retain their
original image references. Mutable references are pinned to their proved config
ID before the build and authenticated again afterward, with a JSON Docker
tag-event history covering the entire interval. Exactly the initial pin is
accepted; every later retag, including B-then-A restore, fails. Immutable
`repository@sha256:<digest>` references instead require matching repository
digest metadata and OCI index identity, never a `docker tag` execution. When a
filtered amd64 layout is used for closure, the original registry index is bound
separately as `source-index.json` and independently digest-checked. OCI configs
are searched recursively for inherited `ONBUILD` external `COPY` and `RUN
--mount` operands before either build driver executes. Every discovered
reference must have a physical layout and the same pin/event proof, with parent
links and exact coverage recomputed during independent validation. Synthetic
stage names do not hide real external images, including
`rocm_onbuild_parent`, and stage aliases are visible only after their
declarations. Native image inheritance
executes those triggers at the ordinary child-build point and inherits base
`ENTRYPOINT`/`CMD` before trigger overrides. Main definitions and contexts are
delivered separately as deterministic, write-sealed memfds over loopback URLs
whose fragments bind their digests. The archived context is independently
censused before use, including canonical hardlink groups, and exact request
records bind each build to those immutable bytes. Rootfs materialization remains
available for independent content, type, link, mode, ownership, and hardlink
comparison but is not a mutable build-input channel. Materialization preserves
raw relative and absolute symlink targets, resolves absolute targets from the
image root, and never follows a final symlink during whiteout or type
replacement. Whiteouts and opaque markers beneath symlink parents resolve their
logical targets and discard the same attribute/ownership state in both the
logical and physical rootfs. Directory/file/symlink/hardlink conflicts remove
the old entry and obsolete subtree before creating the new entry. Explicit file,
directory, and hardlink UID/GID metadata must match the OCI layers; failure to
establish faithful ownership fails the build rather than authenticating
runner-owned substitutes. Rootfs identities encode canonical path-based
hardlink groups, so fresh inode numbers do not change identity but breaking or
recreating a link with restored bytes, metadata, and timestamps is detected.
The
original definition/context paths and identities remain bound to source
inventory, while sealed definition/context paths, entries, and digests bind the
actual argv. Independent validation regenerates the sealed definition and
arguments, recomputes the external-reference census, and compares both
source/sealed identities. Every `FROM` expansion resolves to a recorded base selection or fails. ARG
processing is sequential and distinguishes global, stage-local, and command-line
values, so a later stage-local default cannot retroactively change an earlier
base. Source inventory retains the unexpanded
base declaration and reference digest. When build arguments change that
selection, `resolved_base_inventory_id`, `resolved_base_origin`, and
`resolved_base_reference_digest` explicitly bind the resolved physical base;
all three are checked together, and base payload/scratch validation uses that
resolved identity. The final external reference must have exactly one local-base
entry whose manifest equals `base_image_digest` and whose recorded layout is the
physical layout reinspected for that same config and ordered diff IDs. Classic rootfs payload is validated exactly without
requiring `/Dockerfile`; when that optional file is present, its digest must
match the recorded definition, and any other unexpected payload still fails.
Native Docker loads and successful
converted loads require exact `docker load --input` executions. Exact
`docker image inspect <reference>` stdout must match the selected config ID,
manifest/rootfs identity, and launch record. `archive_inspection` binds
`oci_layout_path`, detached inspection path/digest, manifest/config/layer/diff
IDs, and embedded inspection; the physical layout is reinspected and compared
with both records. Pure OCI and hybrid inputs are independently normalized,
inspected again under the recorded image/manifest constraints, compared for
complete config/layer/rootfs identity, and subjected to the same native
dependency and preload closure before Docker metadata is accepted. Repeated
validation and archive substitution cannot bypass that comparison. Every OCI
run has a physical archive/layout and native closure: daemon-resident images
are exported with a runner-issued `docker image save --output` execution and
reinspected, while input archives retain their load evidence. The acceptance
`driver_image` receives the same detached build-record, offline command,
context/definition, local-base, archive/layout, and normalized output-identity
checks as workload images. Post-cleanup
absence uses the same Docker CLI path and digest as the runtime, with the full
`container inspect` argv and Docker's specific `No such container: <id>` error;
a daemon, permission, or other inspection failure cannot prove absence. Removal
is required on every post-launch path, absence inspection still runs after
removal failure,
and original plus cleanup errors are preserved together. Logical loader paths resolve multi-level
rootfs symlinks to regular content, with dangling, cyclic, or non-regular
preload/cache targets rejected; an image with no `/etc` entry simply has no
cache or preload. Every validation run carrying `oci_runtime` receives the full
OCI archive, native closure, daemon inspection, confinement, and cleanup checks,
not only registered container-image runs. Daemon `Image` and `Id` must equal
the selected config digest and inspected container ID, the launch image argument
must be that config digest, and the cidfile must contain the same container ID.
Launch invocation, outer runtime, and daemon inspection must agree exactly on
command and command string, environment, working directory, user, supplementary
groups, container stop timeout, requested mounts, and requested devices for
ordinary and driver/confinement runs. An optional container-scoped stop-timeout
override emits `docker run --stop-timeout N`; without an override, the runner
inherits image `Config.StopTimeout` when present. The inspected container's
`Config.StopTimeout` and the outer `container_stop_timeout` must both equal `N`.
Docker 29.1.3 probes establish that `docker commit` and `docker load` drop
`StopTimeout` from image config metadata, so it is delivered explicitly at
container scope instead of being claimed as retained image metadata. A default
numeric host UID/GID identity carries its supplementary GPU/device groups
explicitly. Captured `docker info` and buildx
inspection executions use the authenticated physical Docker CLI `argv[0]` and
digest, the launch/build parent execution, the exact cwd, and the exact
environment, including relative `DOCKER_CONFIG` and `BUILDX_CONFIG` values.
Captured `docker info` stdout must match the recorded daemon
identity before remapping claims are trusted, and the runtime and detached
inspection contain identical complete namespace snapshots.
Directory mounts are recomputed with `_tree_identity` and shadow earlier entries
at their targets in request order before closure resolution:
`[inner-file, outer-directory]` exposes the outer provider, while the reversed
order exposes the inner provider. Native closure is evaluated on that actual
derived tree. Final mount-target symlinks resolve to their image referents before
shadowing, preserving the links and matching direct-Docker bytes and providers in
both nested request orders. Every read-only file or directory mount is delivered in a flattened
derived run image rather than a writable bind snapshot. Docker exports the
selected rootfs, and the runner writes a deterministic replacement archive that
removes mounted targets, preserves unaffected original hardlink groups, and
appends sealed trees with canonical hardlink groups. Original and derived
image/archive identities remain separate, with exact
create/export/import/import-inspect/load/inspect/save executions for every mount
delivery. Production and independent validation rebuild every construction
entry from the physical sealed mount, including root metadata and canonical
hardlink groups, and require exact equality with recorded `delivery_entries`
before recomputing that archive byte-for-byte from the export and verified
metadata. Coordinated changes to recorded entries and regenerated derived
artifacts or digests fail with a sealed-source/construction-metadata mismatch.
Independent validation verifies the derived OCI config and flattened diff ID.
Every imported rootfs is inspected and followed by a
deterministic `config_image_archive` load. That archive is recomputed from the
complete original image Config and the inspected import result, avoiding
Dockerfile reparse ambiguity. Every mount import passes the original
`--platform os/architecture[/variant]`; the intermediate inspection must match
those fields rather than silently substituting the daemon-native platform. The
authenticated original OCI config supplies `os.version` and `os.features`.
Loaded Docker inspection must expose the exact original `OsVersion`, while the
saved OCI config must preserve both `os.version` and `os.features`; a missing or
forged required field fails instead of being filled from the original record.
Architecture/os/variant checks still apply to the intermediate and final
images. An arm64/v8 original paired with an amd64 intermediate fails. The final loaded image Config must equal the complete original Config,
including healthchecks, `OnBuild`, labels, working directory, entrypoint/cmd,
environment, and every other field, with `StopTimeout` as the sole intended
omission caused by Docker load. Healthcheck preservation includes `StartPeriod`,
`StartInterval`, and exact `CMD`/`CMD-SHELL` test forms, including multiline and
JSON-looking shell strings. Mounted file, directory, and symlink `mtime_ns`
values are encoded as integer seconds plus a PAX decimal `mtime` string for
fractional nanoseconds. Negative timestamps apply the sign once to absolute
seconds and fraction, so -0.5 seconds is `-0.500000000`, -1.5 seconds is
`-1.500000000`, and integral negative seconds need no fractional PAX header.
Independent validation compares the literal PAX string rather than converting
through `tarfile`'s lossy float, and real-container `stat` checks exact
nanoseconds; unaffected original archive members and nested/hardlink semantics
are preserved. Host writes to the original or sealed mount therefore cannot
alter container reads, even when restored before exit and validation. Initial
directory sealing uses an inode-to-destination mapping that preserves every
hardlink group before calculating identity. Every sealed mount must carry
nonempty `original_source` and `original_source_digest` provenance before
normalization or independent validation, including writable mounts; missing
fields cannot bypass alias checks. Writable mounts also require independent
snapshots and current original identities before their read-only skip, while
allowing the sealed source itself to change for valid writable use. Cached file
snapshots must be regular
single-link files independent of the original mutable source: symlink,
hardlink, and same-file aliases are rejected with `lstat` and `O_NOFOLLOW`
during publication, reuse, normalization, post-run checks, and independent
validation. Directory snapshots must also have a distinct root inode and every
regular file's link count must equal its canonical internal hardlink-group size,
rejecting cross-original links while preserving legitimate internal groups.
Snapshot cache
keys combine the content/tree digest with the canonical original source path,
while each identity record still binds `original_source`, its digest, and the
sealed digest. Cache
hashing uses the ASCII digest, a NUL separator, and `os.fsencode` on the source;
tree-identity JSON hashing also encodes with reversible `surrogateescape`, so
non-UTF-8 bytes remain valid and unambiguous without changing UTF-8 identities.
Execution invocation/terminal, tree-identity, and OCI record digests share one
canonical JSON encoder. It preserves existing UTF-8 and `DC80..DCFF` identities,
normalizes valid high/low surrogate pairs to their scalar codepoint before
hashing, applies the same normalization recursively to object keys and values
before sorting or persisting JSON, and rejects normalized-key collisions instead
of emitting duplicate keys. It emits collision-free `\uXXXX` escapes for every
other unpaired surrogate and keeps unpaired `\ud800` distinct from literal text
`\\ud800`. Persisted JSON
escapes surrogates (`ensure_ascii=True`) so `read_text` and `json.loads` recover
the original surrogateescaped paths.
A per-key `fcntl` lock serializes check, creation, validation, and publication
across threads and processes. Incomplete generations are discarded and rebuilt,
while invalid complete identity records raise explicit cache-integrity errors.
Identity JSON is written to a temporary file, flushed, and atomically renamed;
failures remove partial generations before reuse. Lock files are internal cache
metadata and add no generated evidence fields. Distinct same-content files or
directory trees therefore receive independent snapshots, whereas repeated
mounts of one canonical source reuse them. Archive
construction groups every file by canonical original source, sealed digest, and
canonical relative file or hardlink group, preserving cross-target links and
request-order shadowing without equating unrelated same-content sources.
Initial sealing requires the original file digest or directory tree identity to
equal the sealed identity, catching copy-time mutation. Post-run and independent
validation still recompute both the sealed snapshot and the original file or
complete original directory tree, covering permanent changes and mutations
observed before a later restore. Every directory entry and the root metadata
must match exactly, including `.git/index` digest, mode, size, and `mtime_ns`;
there are no Git-index exemptions. Validator and acceptance-fixture Git probes
use `GIT_OPTIONAL_LOCKS=0` so read-only status and inventory operations cannot
refresh the mounted index. Every mounted ELF,
including disconnected and cross-mount cycles, is inspected at its target-relative path; native inputs must be read-only and stale, shadowed, mutated, or unrecorded providers fail.
Every `run.oci_runtime.execution` equals `run.execution`, and the confined
driver execution equals `driver_confinement.driver.execution`. OCI launches join
the execution census, where identical duplicates deduplicate and conflicting
records or source identities fail.
Digest-check OCI run and daemon inspection records and derive actual network,
mount, capability, privilege, and backend-appropriate AMD/NVIDIA device state
from them. AMD inspection permits exactly `/dev/kfd` and `/dev/dri`; NVIDIA
permits `/dev/nvidiactl`, `/dev/nvidia-uvm`, and numbered `/dev/nvidia<N>` nodes,
with no cross-backend or unrelated additions. `HostConfig.DeviceRequests` must
be absent, null, or empty, so CDI cannot inject devices outside the explicit
path-device census. The pre-image launch `--device <source>:<target>` sequence
must exactly match the requested path devices and inspected `Devices`.
`HostConfig.Tmpfs` must also be absent, null, or empty: the bounded confinement
policy rejects every initial-empty tmpfs shadow rather than admitting an
unmodeled writable filesystem into native closure. Spawn-time inspection
requires `Privileged` to be exactly false, no added capabilities, and the exact
enabled `no-new-privileges` security token before `on_inspect` can run;
false/prefixed variants and missing privilege evidence fail. PID/IPC/UTS/user/cgroup modes must be private rather than host or
joined namespaces. Empty/default `UsernsMode` additionally requires a
container `/proc/<pid>/ns/user` identity distinct from the host, authenticated
Docker daemon user-namespace remapping, or a numeric nonzero-UID workload with
all capabilities dropped; missing evidence, named users without namespace
proof, and every numeric or named UID-zero spelling fail.
`seccomp=unconfined` fails both runtime inspection and ledger
revalidation. A component-local compile or hand-written ledger cannot
satisfy full parity. Generated absolute file references require manifest
coverage unless they are digest-verified entries in the typed immutable-input
registry.

`--stage-only` is a new PR1 mode that installs only beneath `DS_ROOT` and the
package staging directory. In the acceptance configuration it is probe-only for
dependencies: `--skip-deps --skip-artifacts` is mandatory, and privileged,
package-manager, system-Python, and finalize operations are prohibited. External
dependencies come from the isolated `DEPS_ROOT` sysroot, including Triton,
protobuf, DLPack, pybind11, and Python build environments. A per-dependency
table records build-only/bundled-runtime/Debian/external-runtime disposition,
version, destination, license, and consumer, and generates backend package
dependencies. Debian dispositions resolve a physical `.deb` with matching
Package/Version/Architecture and Depends metadata; build-only dispositions
resolve an executable whose runner-captured `--version` output, digest, and
parent execution are validated. Both receive URI/path/digest entries in the
unified offline cache, and build tools join the executable allowlist and global
execution identity checks. Every manifest compiler version probe uses exactly
`[compiler_path, --version]`, the current acceptance-run and driver execution
identities, and the captured physical compiler executable, which must be in the
host allowlist. Production compile methods invoke the manifested compiler
directly as argv[0], with matching captured executable path and digest; a
compiler path mentioned only in a wrapper command string is insufficient.
Propagate the sysroot through CMake, pkg-config,
compiler paths,
Python, Triton, and protoc with an explicit host allowlist and apt/pip/sudo
failure shims. Run acceptance in a mount namespace or container exposing only
`DEPS_ROOT` and allowlisted host tools, with network disabled. Every production
driver image and read-only tool mount that executes `rocm_execution.py` must
supply the pinned `libseccomp.so.2` soname, its resolved target, and the complete
transitive loader dependency closure. The acceptance tool seal includes that
soname explicitly and verifies both paths byte-for-byte instead of relying on an
unrelated executable's `ldd` output to include the runtime-loaded library. Use
`--no-isolation`, no user site-packages, and an offline digest-pinned wheelhouse.
Add a digest-verified offline input cache for models, media, source mirrors,
parser artifacts, and OCI base images with the exact layout expected by each
runner, verified before use and covered by NGC/Hugging Face, git, wget/curl,
Docker pull, apt, and pip failure shims. Hugging Face inventory preserves
`repo_type` and immutable revisions through source-ordered, function-scoped
reaching definitions; after-call assignments, other functions, and control-flow
merges cannot rewrite a call site's revision, and ambiguous values require the
separately typed resolver map. Single-file downloads require matching file
evidence; snapshot downloads and remote `from_pretrained` calls require
recursive cache-tree manifests with per-member content and legal identities.
Imported and assignment aliases preserve the typed Hugging Face callable,
including bound `from_pretrained` aliases and direct `getattr`/factory call
results, so file downloads cannot acquire snapshot evidence or vice versa.
Conditional repository, filename, and subfolder alternatives emit every
statically known URL with independent release and immutable-revision
requirements. `subfolder` prefixes the repository-relative filename, and a
root-level asset cannot satisfy a nested URL. Literal `**kwargs` mappings supply
repository, filename, repository type, subfolder, and revision arguments just
like explicit arguments. Open mappings retain unresolved possibilities;
conflicting static/unresolved repository types or revisions fail instead of
being replaced by defaults or resolver entries, and resolvers cannot override
statically known values. Dynamic Hugging Face repositories use their
callsite-specific `resolution_key` for URL resolution with static/resolver
contradiction checks; a shared legacy `path:REPO` entry is valid only for one
unresolved callsite and cannot bind independent repositories or filenames.
Resolved URLs must also match every statically known repository identity,
revision, filename, repository type, and endpoint before their assets are
accepted, including model repositories without a URL prefix. Repository paths
are canonicalized before comparison, including percent-encoded dot segments, so
literal or encoded traversal cannot substitute a different repository.
`datasets.load_dataset` requires an immutable revision and dataset snapshot
evidence for Hub repositories, while direct `data_files` URLs independently
require file evidence and reject contradictory resolver entries. Lists, tuples,
and nested split mappings retain element-specific evidence and resolution keys;
an unresolved open collection cannot be satisfied by one shared list-level URL.
Packaged builders such as `csv` acquire no fabricated Hub provenance. Canonical
`hf://datasets/...`, `hf://models/...`, default-model, Space, and kernel data
file URIs produce immutable revision-bound file URLs; missing revisions require
typed resolution and mutable revisions fail. OpenCLIP `create_model`,
`create_model_and_transforms`, and `create_model_from_pretrained` share the same
official `hf-hub:` config, safetensors, and default-weight file evidence;
built-in `ViT-B-32`/`openai` resolution requires both weight alternatives.
Unresolved dynamic model names retain a typed local-model alternative and
require explicit Hub resolution with independent per-file URL keys or fail
closed. `add_model_config` registrations and `local-dir:` schemas read sealed
local JSON from the pinned source tree; `local-dir:` and HF create-model configs
require an outer `model_cfg` containing positive-integer `embed_dim` and mapping
`text_cfg`/`vision_cfg` values. Registered model files require those same fields
at the top level; a `model_cfg` wrapper is not a registration and fails closed.
Local-dir tokenizers validate that wrapper and every supplied caller or config
revision: static revisions must be immutable, dynamic expressions require the
callsite resolver, and successful validation adds no Hub downloads. Registered
and built-in non-Hub tokenizers receive the same revision-only validation when
caller or config revision input is present. Local checkpoints and directories do
not invent Hub config or weight assets.
`local-dir:` checkpoint discovery follows
OpenCLIP's preferred filenames and suffix/lexical fallback while requiring sealed
regular-file content digests. A discovered checkpoint suppresses default HF text
weights; no checkpoint or `load_weights=False` enables applicable AutoModel
evidence. Symlinked or otherwise unsealable candidates fail closed, and physical
checkout mutation is rejected. An unsealable `local-dir:` config fails with a
typed unresolved disposition. Config-selected
`model_cfg.text_cfg.hf_model_name` always requires sealed
`AutoConfig.from_pretrained` snapshot evidence, including
for locally registered models and checkpoints. OpenCLIP 3.2.0 acquires config and
both CLIP weight alternatives before clearing checkpoint state, so
`load_weights=False` retains acquisition evidence while still affecting default
text loading. JSON `hf_model_pretrained` is overwritten from that flag,
`pretrained_text`, `pretrained_text_path`, and checkpoint state. `pretrained_hf`
takes priority over `pretrained_text`, with open mappings retaining both
possibilities. Default text weights still require `AutoModel.from_pretrained`
when those effective inputs enable them, regardless of the JSON value. Explicit
`pretrained_text=False` or a text checkpoint path suppresses only AutoModel;
unresolved state preserves every alternative. Tokenizer, text-config, and
text-model revisions require independent immutable resolutions and never inherit
the CLIP config revision. OpenCLIP's
`revision` argument is absorbed into model kwargs and is not a Hub pin, so only
an independently resolved immutable commit can seal those file URLs and their
fallbacks. The `endpoint`
argument likewise belongs to model kwargs and cannot invent mirror provenance;
OpenCLIP evidence uses the official default Hub endpoint. Unscoped built-ins
resolve through sealed OpenCLIP 3.2.0 model configs, with registered configs
taking precedence. `ViT-B-16-SigLIP`, `xlm-roberta-base-ViT-B-32`, and
`roberta-ViT-B-32` select `timm/ViT-B-16-SigLIP`, `xlm-roberta-base`, and
`roberta-base` respectively and require immutable `AutoTokenizer` snapshots
without inventing Hub `open_clip_config.json` downloads. `ViT-B-32` and
`ViT-H-14` select `SimpleTokenizer`; an unscoped name whose config is unavailable
retains a typed unresolved disposition. A dynamic `get_tokenizer` name needs only
its resolved sealed config to clear the provisional unresolved-local marker:
the config then determines whether no tokenizer URL is needed for
`SimpleTokenizer` or an independent immutable revision and snapshot are needed
for a Hub tokenizer. Missing config evidence still fails. `get_tokenizer` on an
`hf-hub:` model additionally requires the Hub config and, when a Hub tokenizer is
selected, `AutoTokenizer.from_pretrained` snapshot evidence; a locally registered
model uses its pinned JSON config without a Hub config download. Sealed
`model_cfg.text_cfg.hf_tokenizer_name` selects the tokenizer repository only from
a truthy outer `model_cfg`. A truthy outer config with a missing, empty, or null
tokenizer name selects `SimpleTokenizer`: sealed config evidence remains
mandatory, while tokenizer snapshot and tokenizer revision evidence are not
required when no caller or config revision input is present. Only an absent or
false outer `model_cfg` falls back to the model repository. Config-selected
relative or absolute tokenizer paths stay local and never create Hub snapshots.
Unscoped registered SigLIP names without an HF source instead require the exact
file selected by OpenCLIP's naming rule: `custom-siglip` uses
`http://storage.googleapis.com/t5-data/vocabs/cc_en.32000/sentencepiece.model`,
`custom-siglip2` uses
`https://storage.googleapis.com/big_vision/gemma_tokenizer.model`, and
`custom-siglip-i18n` uses
`http://storage.googleapis.com/t5-data/vocabs/mc4.250000.100extra/sentencepiece.model`.
A non-SigLIP empty config remains `SimpleTokenizer` with no download. A truthy
non-mapping outer `model_cfg`, a non-mapping selected `text_cfg`, or a present
non-string tokenizer source fails with a contextual `ParityError`; registered
and local-dir source errors name both the tokenizer callsite and config location.
Sealed `tokenizer_kwargs` merge with caller kwargs using caller precedence. A
static config `tokenizer_kwargs.revision` is used only when the caller omits a
revision and takes precedence over resolver entries; a dynamic caller requires
its own resolution. Explicit `None`, empty strings, and non-string or container
literal revisions fail before resolver lookup, while genuine unresolved
expressions keep typed resolution. Constructor-valued `set()`, `frozenset()`,
`dict()`, `object()`, and `type(None)` revisions fail in direct and closed-`**`
forms even when valid resolver evidence is available. Closed `**` mappings
receive the same presence/type checks; genuinely dynamic mappings and shadowed
builtins retain resolver behavior.
Effective revision type and immutability are validated before accepting tokenizer assets, and derived
repositories never inherit the CLIP config revision. Tokenizer and text-tower
repository identities and URLs are rewritten to their final config-selected
values before generic resolver comparison, so `resolved_urls` must match those
final identities and immutable revisions rather than the provisional `hf-hub:`
model repository. The caller revision reaches
`AutoTokenizer.from_pretrained` and
cannot be replaced by the config revision; mutable `main` fails without a typed
immutable resolution. File URLs follow `hf_hub_url` identity:
filename/subfolder paths and revisions are percent-encoded, explicit endpoint
mirrors are preserved, and unencoded assets cannot satisfy encoded URLs.
`functools.partial` retains the underlying API and evidence kind even when
invoked with zero arguments; open positional/keyword partials preserve static
repository, filename, revision, and API identity, while invocation keywords can
override bound values. Bound and open alternatives retain independent evidence,
including open `data_files` collections. Recursive snapshot and immutable-revision
evidence remain mandatory where applicable.
Importlib,
`__import__`, supported star exports, and `huggingface_hub.file_download`
imports preserve callable identity. The tree API URL strips model/dataset/Space
web prefixes correctly.

Generic HTTP discovery handles `url=`/`uri=` keywords, request-method
positional URLs, common session/client forms, and imported requests/httpx/
urllib aliases without treating arbitrary mapping `.get()` calls as downloads.
Client semantics follow the resolved library identity rather than the alias spelling.
Request constructors resolve through the same canonical identity, including both
cross-aliased spellings, so direct construction and prepare/send flows retain the
originating library's query and request-object semantics. Stored constructor
attributes take precedence over syntactic session, opener, and non-HTTP
constructor shortcuts. Concrete replacements supply their own constructor and
client-parameter semantics, while fully resolved local callables continue through
local-call return analysis. Mixed concrete constructors and local callables
preserve both result alternatives without manufacturing an unknown result for an
alternative already handled as a constructor. Stored `functools.partial` values
use the ordinary synthetic partial-call composition, including bound positional
and keyword parameters and client defaults. Canonical constructor fallback
represents only genuinely unresolved stored alternatives and forms a conservative
union with concrete constructor, local-call, and partial alternatives.
Constructor assignments such as `s = requests.Session()` and
`c = httpx.Client()` mark even abbreviated receivers as HTTP clients;
`requests.sessions.Session`, imported constructor aliases, and annotated
assignments receive the same tracking. Constructor attributes resolve through
module aliases such as `rq.Session()` and `hx.Client()`, and synchronous or
asynchronous context-manager assignments retain the client marker. Assigned
function and bound-method aliases propagate the same marker through live
lexical scopes. Functions and lambdas are analyzed after late bindings, with
re-analysis of the module and active function when enclosing-binding versions
change. Uninitialized parameters remain unknown and retain compatible dynamic
call sites; only literal `None` and other proven non-HTTP values suppress them.
Parameters, imports, and local assignments shadow outer clients;
`global`/`nonlocal` writes update their proper enclosing bindings. Competing
writers use finite conservative reaching-value unions rather than oscillating,
and every reachable HTTP marker is evaluated for compatible call and constructor
interpretations. Assigned `Session`, `Client`, and `AsyncClient` attributes retain
constructor markers, with constructor objects distinguished from instances so
unbound methods skip their receiver argument. Conditional receivers,
constructors, module-attribute aliases, and context managers preserve markers,
and unaliased dotted imports bind their top-level module. General attributes
propagate only through module/namespace receivers, so instance data lookups are
not HTTP downloads. Dotted attributes, subscripts, and exact named factory
receivers retain session/client calls without reinterpreting adapter, `__dict__`,
or `client_config` data; real `httpx._api` functions remain in scope, and
`http_client_factory`/`http_session_factory` forms are recognized. Conditional
receivers containing constructors retain compatible instances. Structured and
Python-instance alternatives survive HTTP-marker unions, including conditional
constructor classes. Module and function-local attribute assignments use their
stored values instead of automatically inheriting the receiver's HTTP identity.
Conclusively non-HTTP values, including unshadowed builtins, produce no HTTP
markers or offline-asset requirement. Receiver fallback represents only
unresolved stored possibilities; mixed alternatives retain the conservative
union of stored HTTP markers and that fallback, while shadowed builtins remain
unresolved. Unshadowed `getattr`, `__import__`, `list`/`tuple` conversion, and
subscripted constructors propagate their actual static markers.
Static `importlib.import_module` calls provide the same module markers, including
through imported aliases and `functools`; `__import__('functools',
fromlist=['partial'])` is equivalent. `functools.partial` snapshots its callable
and bound positional/keyword values, composes them with invocation arguments,
and retains URLs for bound methods, unbound methods, and zero-argument
invocations. Invocation keywords override matching partial-bound keywords only
when every mapping alternative contains the key; an empty alternative preserves
bound and local-default values. Unknown `**kwargs` alternatives retain both the
bound and resolved possibilities without treating either as stale, and resolver
entries apply to unresolved alternatives while static alternatives remain
independently pinned. Closed conditional mappings do not invent additional open
revisions or repositories. An open `**BOUND` never hides an explicit invocation:
its literal URL expression and the independent bound alternative both require
full-URL evidence.
`urllib.request.Request`, `httpx.Request`, and `requests.Request().prepare()`
produce typed request values that survive aliases. `urlopen` and synchronous or
asynchronous client `send` calls consume the originating URL rather than the
request object's expression; known non-request `send` arguments remain excluded.
A literal request URL is pinned: an equal callsite resolver entry is redundant but
accepted, while a contradictory entry fails. Dynamic request URLs retain the
outer call expression in their callsite-specific resolver keys.
`requests.Session.prepare_request` and synchronous/asynchronous
`httpx.Client.build_request` return the same typed request values, including
through bound and unbound method aliases. `urllib.request.build_opener` produces
an `OpenerDirector` marker; direct, chained, aliased, and unbound `open` calls
accept literal, dynamic, or `Request` inputs and the `fullurl=` keyword.
Constructor-identified and annotated `queue.Queue` values are non-HTTP across
method scopes, including tracked `_input_queue` attributes and `.put`/`.get`/
`.send`. This exclusion is reaching-value sensitive: later or conditional client
assignments cannot permanently suppress genuine `self.session`/`self.client`
downloads, while receivers still known to be queues remain excluded. Bare
annotations are non-mutating and never clear an already assigned client.
Requests and HTTPX `params` participate in offline resource identity for direct
calls, request constructors, and prepare/build/send flows. Static dictionaries
and lists/tuples of pairs preserve insertion order, repeated keys, scalar types,
and encoding. Parameter merging retains the original URL and invokes the official
client constructor once when parameters apply; normalization is separate only
when no parameters are present, preventing duplicate scheme/port/path
normalization. Direct `httpx.Request` construction retains direct-request
semantics, while module/client/build-request paths use one
`Client(params=...).build_request` with raw default and call parameter presence.
Empty defaults with an omitted call preserve an old query; an explicit empty call
removes it. Requests appends encoded parameters to an existing query; HTTPX
replaces it, including with an empty parameter set. Dynamic parameters require a
typed full-URL resolver entry instead of dropping the query, and base-only
evidence or contradictory resolver entries cannot satisfy a parameterized URL.
`httpx.Client(params=...)` and `requests.Session.params` defaults join the same
identity calculation. Mapping parameters override matching default keys without
changing their insertion position; Requests pair lists replace Session defaults,
while HTTPX merges pair lists by key. Bound method aliases and partials read
their receiver's live parameter state at invocation time, so reassigning
`client.params` replaces constructor defaults with HTTPX semantics. Repeated and list
values survive, and `params[...]` writes and `params.update(...)`, including
keyword-only updates, retain reaching order and values. Mutable function
defaults and partial-bound mappings/lists preserve reference semantics:
subscript mutations update live values at each callsite, structured rebinding
leaves the original object intact, and string rebinding remains value-based.
Release member IDs append the full resource URL's UTF-8 bytes as lowercase hex,
so scheme, userinfo, port, host, repository path, query, or empty-path
differences cannot collide at one member path. The hex suffix is deterministic,
injective, and schema-compatible; the complete unencoded URL remains in the
release record's typed `origin` for validation.
Raw URLs are normalized with the installed Requests and HTTPX request
constructors, whose versions are bound into generator identity. Requests retains
IPv6 brackets, escapes userinfo `@` and later fragment `#` characters, and drops
empty `?`/`#` delimiters. HTTPX preserves valid and invalid escape triplets,
uppercase-scheme default ports, query braces, and trailing empty delimiters;
empty parameters replace the old query and remove its delimiter. Both remove dot
segments without collapsing duplicate slashes and use punycode for raw Unicode
hosts. Requests decodes percent-encoded unreserved host letters, while HTTPX preserves them;
both lowercase hosts and percent hex. They percent-encode
raw Unicode, userinfo, tabs, `|`, `^`, and control characters according to their
own rules: Requests adds `/` for an empty path and encodes backslashes and square
brackets; HTTPX leaves backslashes, `|`, `^`, valid reserved characters, and
existing escapes undisturbed, rejects non-printable ASCII, and keeps an empty
path empty. Raw query spaces use `%20`; encoded `params` use form encoding.
Assigning `full_url` on urllib requests or `url` on Requests/HTTPX requests,
including through `httpx.URL` or `setattr`, replaces the request marker's base.
Unprepared Requests preserve and reapply constructor params, and replacing their
`params` rebuilds the URL. A prepared `requests.PreparedRequest` instead uses the
assigned URL directly and does not rebuild when its `params` attribute changes.
Aliases in either direction and branch unions retain every current URL, dynamic
assignments require full-URL resolution, and constructor URLs cannot leave stale
evidence behind.
Mixed bound/unbound `request`/`get`/`stream` calls use receiver compatibility rather
than arity, preserving optional arguments. Method-first handling applies to
`request` and proven HTTPX `stream` receivers, while URL-first wrappers retain
their first URL expression, including unresolved variables and URL-returning
calls, without inventing URLs from methods or optional values. Arbitrary valid
HTTP method tokens, including unresolved or factory methods and aliases, are
supported consistently for `request` and `stream`.
Method constants and unions including `TRACE` and `CONNECT` resolve without
treating an HTTP verb as a download URL.
Docker info proof must finish no later than the launch it authenticates.
Comprehension targets stay comprehension-local, loop-else bodies retain lexical
parents, and methods and class-body lambdas skip every class namespace.
`httpx.AsyncClient` is recognized in direct, aliased, constructor-bound, and
async context forms.
Reaching-definition analysis invalidates imports, deletions, repeated-loop
bindings, and comprehension assignment expressions, and merges loop-else paths
conservatively; comprehension-local targets do not leak. Open unpacking retains
known elements plus unknown possibilities, starred sequence alternatives remain
separate, and set destructuring is unordered. While tests reevaluate from every
loop-head state with short-circuit merging and final-test effects. Unknown star
imports suppress builtin assumptions for every name they may export. Ambiguous
revisions always require their callsite's typed resolver entry. Every statically
known Python HTTP URL alternative emits its own URL/release record. Residual
dynamic HTTP URLs carry a `resolution_key` of the form
`path:http:line:column:expression`, so independent callsites require independent
resolver entries. Local helper calls use the outer invocation's line and column
with the inner URL expression, and the same outer identity applies to
`snapshot_download` helpers. A legacy `path:expression` entry remains valid only for one
unresolved HTTP callsite; a legacy key colliding across callsites fails rather
than silently sharing one URL. URL download and mutable
content semantics are derived from each regex match's own source position, so
documentation-first/download-second non-archive and mutable URLs cannot bypass
offline evidence. Shell continuations are folded before associating URLs and
image references with `curl`, `wget`, `docker pull`, and other download commands;
continued non-archive payloads require sealed file evidence. Every download
variable reference must resolve, including commands with literal or commented
decoy URLs. Expansion uses assignments reaching each exact occurrence, including
FetchContent declarations, rather than after-call values or whole-file maps.
Nested variables expand to a fixed point and residual references fail before
URL/image extraction; `except*` blocks receive the same scoped Python download
analysis as ordinary `try` blocks. Docker image identities are expanded and unresolved values fail closed. Git clone instructions are parsed with their destination,
branch/tag, `cd`/`git -C`, and checkout sequence. Default HEAD and conflicting
checkouts fail; every selected revision must equal the locked commit, with tags
resolved only through the callsite's typed revision mapping and bound into the
inventory identity. A runner-executed HTTPS
client captures every raw API array page, response status,
URL, digest, and `Link` header, follows cursor links without repeats, and
requires a terminal page. Normal file `oid` values are recomputed as Git blob
IDs from physical bytes; LFS pointer and payload IDs and sizes are checked
independently. The detached snapshot-tree signature covers the complete member
set, pagination request, and source execution. Fixture replay is rejected as
production evidence. Define the fresh-host baseline as declared OS/driver/runtime packages and
prohibit unmanaged `/opt/tritonserver` or `/opt/tritonclient` content. Verify
runtime closure with `DEPS_ROOT` absent using ELF, plugin-load, and Python-import
checks. Probes use isolated `python3 -I -S -B` startup, an exact sanitized
environment, explicit import roots, and physical loaded-path evidence. Wheel
imports derive from `top_level.txt` and `RECORD`, including multiple packages,
namespace packages, and single modules. Every independent literal or resolved
`dlopen` record must have matching scanner/build edges, even when no dynamic
edge was declared in advance. Native mappings must include the manifest
dependency closure and exclude NVIDIA libraries and dependency-root paths;
every additional mapping must resolve to a validated package, dependency, or
reviewed system-runtime object with matching physical identity. A later complete `DEPS_ROOT` installer requires the
same confinement proof. The acceptance driver enumerates every ledger
`build_method`, including separately built UDP, CUDA-example, text-embedder,
PyDS, and `deepstream_libraries` wheel artifacts, builds/installs them into the
isolated roots, then regenerates the manifest and fails every missing artifact.
A ledger-driven source manifest covers every supported packaged build workflow,
recursive submodules or immutable fetch instructions, and the shared Make
fragment. Rebuild-from-packaged-sources runs after checkout renaming. Packages,
wheels, and containers include actual-closure notices, per-tree licenses, and
corresponding source or a compliant written offer. Build scheduling is
topological and blocks dependents on prerequisite failure. Resume fingerprints
include prerequisite artifact digests and invalidate downstream outputs when
they change. Acceptance starts with newly empty `DS_ROOT` and package-staging
directories, or proves every manifested artifact came from the current run.
The AMD launcher sanitizes loader hooks and sets backend-specific `LD_LIBRARY_PATH`,
versioned and unversioned `GST_PLUGIN_PATH[_1_0]`,
`GST_PLUGIN_SYSTEM_PATH[_1_0]`, `GST_REGISTRY[_1_0]`, isolated
`PYTHONPATH`/virtual-environment, and model-repository paths. PR1 adds a trusted
Python bootstrap that clears inherited `PYTHON*` settings, uses isolated mode
with an explicitly validated `sys.path`, disables user site and startup hooks,
and inventories or disables `.pth`, `sitecustomize`, and `usercustomize` before
loading `_pydeepstream`. Test cross-backend `.pth`, `PYTHONHOME`, startup-hook,
and user-site poisoning. PR1 replaces `scripts/rtpmanager/update_rtpmanager.sh`
for staged builds with an offline digest-pinned source cache and immutable full
GStreamer commit; build the patched RTP manager, RTSP, and video-parser plugins
into `DS_ROOT`/`DEPS_ROOT` without overwriting system DSOs, and test RTSP EOS,
slow input, stream deletion, and H.264 parsing before PR9. Separate package
validation explicitly tests the opt-in system-integration path and uninstall.

Then run the complete ledger, including:

- source4 behavior with four active AMD-compatible streams and validated
  inference/tracker metadata; exact NVIDIA sample assets remain an explicitly
  blocked separate entry until their license permits AMD use;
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
  mAP/recall, classifier accuracy, segmentation IoU, tracker MOTA/IDF1/HOTA and
  ReID embedding/Rank-1 thresholds recorded per workload on identical datasets
  and aggregation rules rather than frame-visual checks only;
- a machine-readable performance record for every end-to-end workload, with
  configuration/install/asset digests and a baseline resolving to the immutable
  baseline-run registry. Current and baseline records use the same backend,
  hardware, toolchain, workload, configuration, input, stream-set, units, and
  latency-protocol identities; AMD acceptance is AMD-to-AMD and CUDA regression
  uses its fixed NVIDIA host. Baseline throughput resolves to the typed baseline
  record rather than a duplicate ledger value. Require positive warmup and
  measured frame/time minima, a policy-pinned minimum latency-sample count,
  and content-addressed per-frame/source latency samples used to recompute
  nearest-rank p50/p95/p99 aggregate and per-stream percentiles and counts.
  Every sample has a monotonic clock ID and start/end timestamps; the shared
  measured interval is derived from extrema and throughput is recomputed from
  physical baseline and current sample files independently. Raw profiler
  process/device activities determine the complete consumer set, and timestamped
  observations determine independent peaks and final retained memory; an
  expected-consumer array cannot omit a worker. Each current and baseline
  profiler document uses `deepstream-memory-profiler-json-v1` and carries a
  `production` identity binding the workload execution ID, actual workload PID
  and `/proc` start-tick generation, selected device UUID,
  producer/version/capture execution IDs, exact absolute output path, and
  sampling interval. The PID/device pair must occur in the consumer set and
  match `workload_gpu_activity` when present. The start ticks must match the
  authenticated direct, wrapped, attach-style, or OCI target observation.
  Unwrapped activity-traced and ORIGIN-only runs use
  `target_process_observation`; a tracer PID/start-tick pair cannot satisfy the
  direct terminal fallback, and missing target lifecycle evidence fails. These
  bindings prevent PID reuse or an unrelated low-memory process or GPU from
  satisfying the budget.

  The corresponding platform `memory_profiler` authenticates the approved tool
  identity and version exactly as for workload profiling, and the same identity
  is covered by `toolchain.memory_profiler` and its digest. Production AMD and
  NVIDIA require explicitly approved `rocm-memory` and `cupti-memory` producer
  kinds respectively. The profiler execution is a successful child of the
  workload execution and invokes exactly:
  `<path> --pid <PID> --process-start-ticks <TICKS> --device <UUID>
  --interval-ns <N> --output-file <PATH> --workload-execution-id <ID>
  --producer-execution-id <ID> --version-execution-id <ID>
  --capture-execution-id <ID>`.
  Producer startup and every sample must fit the authenticated target's start
  through target-exit observation on host, wrapped, attach-style, and OCI runs.
  Because that start is derived from `/proc/uptime` and scheduler ticks, its
  lower-bound comparisons use `target_started - PROCESS_START_TIME_TOLERANCE_NS`.
  Thus the derived start may exceed target exit, producer start, or a sample by
  at most 20 ms, while the target-exit upper bounds remain exact and later
  evidence fails. PID/start-tick generation checks remain exact. The producer
  must also finish inside the outer execution interval. A wrapper
  or tracer terminal exit cannot extend the target lifetime, so samples after
  child exit fail even when the wrapper remains alive. Consecutive samples for
  each PID/device are separated by more than zero and at most `N` nanoseconds,
  with `0 < N <= 1,000,000,000`. Raw activities and observations are accepted
  only from this digest-bound producer output. Execution envelopes
  live in `performance.memory_profiler` and platform evidence; raw production
  identity contains only their IDs, avoiding recursive execution records in the
  hashed raw output.

  `performance.memory_profiler.output_capture` is the same runner-issued
  post-profile `/usr/bin/sha256sum -- <PATH>` protocol used for workload
  activity, parented to the memory-producer execution. Its stdout digest must
  match `performance.profiler_digest`,
  `performance.memory_profiler.output_digest`, and the current raw file. Wrong
  producer/version, copied production IDs without the authenticated executions,
  wrong PID/device, excessive intervals, stale output, and substituted capture
  fail on AMD and NVIDIA alike. Protocol identity is separate from run-specific
  profiler bytes. Summed independent peaks are explicitly a conservative metric.
  All streams share the measured interval: aggregate
  throughput equals
  frames/time and the sum of per-stream frames/time within the pinned arithmetic
  tolerance. Record peak/retained per-process/device memory from the
  authenticated AMD/NVIDIA memory producers and reconcile their sums with aggregate results. Fixed
  reference hosts enforce explicit regression, peak, and retained memory budgets
  with `retained <= peak`; cross-GPU CUDA comparisons are informational and
  subject to the license publication rule;
- a two-second four-stream stress run with concurrent AMD and NVIDIA workers,
  exactly 100 dynamic add/remove cycles and 100 pipeline restarts numbered
  1..100 with the canonical source identities and
  workload digest from the independent catalog. Require continuous per-source
  progress, fresh output after every re-add, identical source-key sets in every
  record, and the pinned nonzero per-source frame deltas after every restart.
  Record an initial checkpoint plus one after every restart with elapsed time,
  cycle/restart identity, and cumulative per-source counters. Cycle and restart
  records carry matching timestamps/counters; final totals reconcile with the
  final checkpoint and restart deltas, and every policy-bounded interval shows
  progress from every source. Include bounded quiescence durations, final
  live-object/FD limits, host/device allocations, live pools, and mappings after
  quiescence. Derive resource growth slopes and post-plateau growth from those
  checkpoints rather than accepting self-reported slopes. PR1's independent
  policy pins the cache plateau origin, per-resource growth limits, progress
  interval, and final object/FD baselines. Peak limits apply to checkpoint zero
  as well as every later checkpoint. A raw execution document supplies terminal
  status, GPU/sanitizer/leak reports, cycle/restart/checkpoint records, and
  resource observations. Per-cycle/source output chunks in a content-addressed
  binary stream prove unique fresh output after every re-add. Each checkpoint has
  one measured monotonic timestamp shared by its cycle, restart, and output
  records, and quiescence must fit within the measured restart interval. Leak/tracer
  reports, missing dumps, insufficient samples, early exit, incomplete cycles,
  sanitizer failures, and GPU errors fail aggregation. Bind worker start/end and
  ordered per-output-chunk monotonic timestamps inside the runner invocation and
  terminal interval, and require at least the configured two measured worker seconds. Archived
  execution path mappings are digest-bound and every relocated input still passes
  physical identity, source commit/tree, and execution-containment validation.
  For every stress-required behavior, a `stress_sessions` record pairs matching
  AMD and NVIDIA workload digests. Its canonical physical orchestration document
  binds both raw worker digests and execution IDs, exact barrier participants,
  and coordinator wall-clock ready/start/end intervals. Each worker's host-local
  session start/end must equal its validated invocation/terminal wall timestamps.
  Runner-issued ready, barrier-release, spawn, and completion executions bind the
  coordinator and target process IDs, exact observation code/output, parent
  executions, and observed timestamps. Spawn observations must fall inside the
  worker's startup interval, and completion observations must fall between its
  process-exit and runner-terminal timestamps. Every observation reports one
  authenticated `clock_domain` (hostname and machine ID), which must match the
  top-level host observation when present; cross-host skew cannot manufacture
  overlap. These executions join the global census and executable allowlist. The
  common barrier must precede both coordinator-observed starts. Each worker's
  validated evaluation platform must match that authenticated clock domain.
  Each raw workload records its PID and `/proc/self/ns/time`; both must match
  the runner-captured worker terminal PID and `/proc/<pid>/ns/time` identity,
  and the session binds that same PID and namespace. Self-reported namespaces
  without matching execution evidence fail. Both workers must share that Linux
  time namespace before their raw monotonic
  intervals can be compared. Within that domain, the digest-bound raw workload
  `started_monotonic_ns`/`ended_monotonic_ns` intervals must have strictly
  positive overlap; delayed coordinator completion observations cannot extend
  a finished workload to manufacture concurrency. Worker monotonic timestamps
  otherwise remain scoped to each worker's own execution, and monotonic values
  are never compared across distinct physical hosts. The intentional
  two-second/100-cycle workload is unchanged, and serialized workers fail even
  when each worker passes its own duration checks.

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
