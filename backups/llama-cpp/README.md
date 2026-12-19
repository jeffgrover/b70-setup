# Restore the Intel llama.cpp runtimes

This directory preserves the source needed for the two builds active on December 19, 2026. The bundle contains the exact local merge and five backported commits, including their history. It needs two public Git commits as prerequisites. The patch provides a second way to reconstruct the exact final source tree from just the upstream prerequisite. Neither backup includes build binaries, oneAPI packages, GPU drivers, model weights, or the separate Pi/OpenCode configuration in the user's home directory.

| Source | Commit | Role |
|---|---|---|
| `ggml-org/llama.cpp` | `d270642232e6a6c92a5d4522a163b95efd842b1a` | Upstream parent of the custom merge and base of the patch |
| `ljedrz/llama.cpp` | `06186cea7e07dd6fc744a3a653ee28da69ad07d0` | Inkling fork parent of the custom merge |
| This directory's bundle | `1ba34e8ffe7a627a49836b607c3d3f20bb0b1760` | Custom runtime's exact branch tip |
| `ggml-org/llama.cpp` | `66ec941668edabe27c88a0dfcd1c2a4825d6ceea` | Mainline runtime for Muse Glimmer 1.5 |

The custom tip's Git tree is `423cf737f6395c9d50499848d333c093db6eee6c`. On December 19, both the bundle and patch were independently verified in a fresh repository after fetching their public prerequisites. The bundle reproduced the original commit, and the patch reproduced the same tree.

## Restore the custom branch

Run from the root of a checkout of this Intel repository. Choose an empty `restore_dir` on a filesystem with enough room for llama.cpp and its build. These commands create a new checkout and do not change the active server.

```bash
intel_dir="$PWD"
restore_dir=/tmp/restore-intel-llama
mkdir -p "$restore_dir"
git init "$restore_dir/custom"
git -C "$restore_dir/custom" remote add upstream https://github.com/ggml-org/llama.cpp.git
git -C "$restore_dir/custom" remote add inkling https://github.com/ljedrz/llama.cpp.git
git -C "$restore_dir/custom" fetch --no-tags upstream d270642232e6a6c92a5d4522a163b95efd842b1a
git -C "$restore_dir/custom" fetch --no-tags inkling 06186cea7e07dd6fc744a3a653ee28da69ad07d0
git -C "$restore_dir/custom" bundle verify "$intel_dir/backups/llama-cpp/intel-unified-1ba34e8ff.bundle"
git -C "$restore_dir/custom" fetch "$intel_dir/backups/llama-cpp/intel-unified-1ba34e8ff.bundle" HEAD:refs/heads/intel-unified
git -C "$restore_dir/custom" switch intel-unified
test "$(git -C "$restore_dir/custom" rev-parse HEAD)" = 1ba34e8ffe7a627a49836b607c3d3f20bb0b1760
test "$(git -C "$restore_dir/custom" rev-parse HEAD^{tree})" = 423cf737f6395c9d50499848d333c093db6eee6c
```

If the Inkling prerequisite is unavailable, create another fresh repository, fetch the upstream prerequisite, check it out, and apply the patch. This recreates the source tree but not the custom merge history or commit ID.

```bash
git init "$restore_dir/custom-from-patch"
git -C "$restore_dir/custom-from-patch" fetch --no-tags https://github.com/ggml-org/llama.cpp.git d270642232e6a6c92a5d4522a163b95efd842b1a
git -C "$restore_dir/custom-from-patch" switch --detach FETCH_HEAD
gzip -dc "$intel_dir/backups/llama-cpp/intel-unified-1ba34e8ff.patch.gz" | git -C "$restore_dir/custom-from-patch" apply --index -
test "$(git -C "$restore_dir/custom-from-patch" write-tree)" = 423cf737f6395c9d50499848d333c093db6eee6c
```

## Restore mainline source

```bash
git init "$restore_dir/mainline"
git -C "$restore_dir/mainline" fetch --no-tags https://github.com/ggml-org/llama.cpp.git 66ec941668edabe27c88a0dfcd1c2a4825d6ceea
git -C "$restore_dir/mainline" switch --detach FETCH_HEAD
test "$(git -C "$restore_dir/mainline" rev-parse HEAD)" = 66ec941668edabe27c88a0dfcd1c2a4825d6ceea
```

## Rebuild and validate

The active December 19 builds used Intel oneAPI compiler 2026.3.0, MKL 2026.3, oneDNN 2026.1, Level Zero driver 1.14.37020, and Ubuntu kernel 7.0.0-48-generic. Install those components or assess newer versions separately. `setvars.sh` selects installed libraries. Confirm its selected MKL and oneDNN versions before comparing performance. Configure and build each source directory in a separate build directory:

```bash
source /opt/intel/oneapi/setvars.sh > /dev/null
/opt/intel/oneapi/compiler/2026.3/bin/icpx --version
for source_dir in "$restore_dir/custom" "$restore_dir/mainline"; do
  cmake -S "$source_dir" -B "$source_dir/build" \
    -DCMAKE_C_COMPILER=/opt/intel/oneapi/compiler/2026.3/bin/icx \
    -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2026.3/bin/icpx \
    -DCMAKE_BUILD_TYPE=Release -DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL \
    -DGGML_SYCL_DNN=ON -DGGML_SYCL_F16=ON -DGGML_SYCL_GRAPH=ON \
    -DGGML_SYCL_HOST_MEM_FALLBACK=ON -DGGML_SYCL_SUPPORT_XMX=ON \
    -DGGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_UI_HUGGING_FACE=OFF
  cmake --build "$source_dir/build" --target llama-server llama-bench test-backend-ops -j 6
done
```

The server's configuration in `llama-swap.yaml` also depends on the model files and the systemd `LLAMA_ARG_FIT` and `LLAMA_ARG_FIT_TARGET` settings described in the main README. The recorded tests and model paths are in [the December 19 benchmark report](../../docs/benchmarks/2026-12-19-muse-glimmer/README.md). Verify `--list-devices`, the targeted SYCL operators, the configured 128K allocation, and text, vision, and tool calls on the B70 before replacing either active runtime. Compare performance with the retained build while the GPU is idle. Switch the service to the validated paths and restart llama-swap only after those checks.
