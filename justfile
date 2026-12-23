set shell := ["bash", "-euo", "pipefail", "-c"]

build_dir := env("LUCENT_BUILD_DIR", "build")
jobs := env("LUCENT_JOBS", "")
ccache_opts := "CCACHE_BASEDIR=$(pwd) CCACHE_NOHASHDIR=1 CCACHE_SLOPPINESS=pch_defines,time_macros,include_file_mtime"

default:
    @just --list --unsorted

configure type="Release":
    eval {{ccache_opts}} cmake -S . -B {{build_dir}} -G Ninja -DCMAKE_BUILD_TYPE={{type}} -DLUCENT_ENABLE_PCH=ON

build type="Release":
    @if [ ! -f {{build_dir}}/build.ninja ]; then just configure {{type}}; fi
    @if [ -n "{{jobs}}" ]; then eval {{ccache_opts}} cmake --build {{build_dir}} --parallel {{jobs}}; else eval {{ccache_opts}} cmake --build {{build_dir}} --parallel; fi

test filter="":
    just build Release
    @if [ -n "{{filter}}" ]; then ./{{build_dir}}/lucent_tests "{{filter}}"; else ./{{build_dir}}/lucent_tests; fi

metal-test filter="[metal]":
    just build Release
    MTL_DEBUG_LAYER=1 ./{{build_dir}}/lucent_tests "{{filter}}"

metal-smoke: build
    #!/usr/bin/env bash
    set -euo pipefail
    work=$(mktemp -d)
    trap 'rm -rf -- "${work:?}"' EXIT
    for scene in cornell_box test_above_water_sds caustics_bdpt volumetric_fog_fire hero_cloudscape_v2 hero_wave_optics_corona; do
        LUCENT_METAL_TARGET_MS=45 MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 ./{{build_dir}}/lucent "scenes/${scene}.json" -o "$work/${scene}.png" --backend metal --sampler sobol --width 64 --height 40 --spp 2 --no-denoise
    done

# Verify disk pipeline archive reuse and corrupt-archive recovery across processes.
metal-cache-test: build
    #!/usr/bin/env bash
    set -euo pipefail
    work=$(mktemp -d)
    trap 'rm -rf -- "${work:?}"' EXIT
    export LUCENT_METAL_CACHE_DIR="$work/cache"
    render() {
        ./{{build_dir}}/lucent scenes/test_above_water_sds.json -o "$work/$1.png" --backend metal --width 64 --height 64 --spp 4 --no-denoise
    }
    render cold
    archives=("$LUCENT_METAL_CACHE_DIR"/*.binarchive)
    test -s "${archives[0]}"
    ln "${archives[0]}" "$work/original"
    render warm
    test "$work/original" -ef "${archives[0]}"
    cmp "$work/cold.png" "$work/warm.png"
    printf broken > "${archives[0]}"
    render repaired
    test -s "${archives[0]}"
    test ! "$work/original" -ef "${archives[0]}"
    cmp "$work/cold.png" "$work/repaired.png"

check:
    just build Release
    ./{{build_dir}}/lucent_tests

verify:
    just check

render scene output="renders/out.png" backend="auto" spp="64":
    just build Release
    mkdir -p "$(dirname {{output}})"
    ./{{build_dir}}/lucent {{scene}} -o {{output}} --backend {{backend}} --spp {{spp}}

clean:
    rm -rf {{build_dir}}

cache-stats:
    @if command -v ccache >/dev/null 2>&1; then ccache -s; elif command -v sccache >/dev/null 2>&1; then sccache --show-stats; fi

format:
    @CF=$(command -v clang-format || true); \
    for p in /opt/homebrew/opt/llvm/bin/clang-format /opt/homebrew/bin/clang-format /Library/Developer/CommandLineTools/usr/bin/clang-format; do [ -z "$CF" ] && [ -x "$p" ] && CF="$p"; done; \
    test -n "$CF" || { echo 'clang-format not found' >&2; exit 1; }; \
    find include src tests -type f \( -name '*.hpp' -o -name '*.h' -o -name '*.cpp' -o -name '*.mm' -o -name '*.metal' -o -name '*.metalh' \) -print0 | xargs -0 "$CF" -i; \
    if command -v ruff >/dev/null 2>&1; then ruff format scripts; fi

format-check:
    @CF=$(command -v clang-format || true); \
    for p in /opt/homebrew/opt/llvm/bin/clang-format /opt/homebrew/bin/clang-format /Library/Developer/CommandLineTools/usr/bin/clang-format; do [ -z "$CF" ] && [ -x "$p" ] && CF="$p"; done; \
    test -n "$CF" || { echo 'clang-format not found' >&2; exit 1; }; \
    find include src tests -type f \( -name '*.hpp' -o -name '*.h' -o -name '*.cpp' -o -name '*.mm' -o -name '*.metal' -o -name '*.metalh' \) -print0 | xargs -0 "$CF" --dry-run -Werror; \
    if command -v ruff >/dev/null 2>&1; then ruff format --check scripts; fi
