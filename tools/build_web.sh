#!/bin/bash
# Builds the engine for browsers, twice: with and without the newer "relaxed" instructions.
# Threads in a browser still need the nightly compiler, which builds the standard library for them.
set -e
cd "$(dirname "$0")/.."
link="-C link-arg=--shared-memory -C link-arg=--import-memory -C link-arg=--max-memory=3221225472"
for name in __stack_pointer __tls_size __tls_align __wasm_init_tls; do link="$link -C link-arg=--export=$name"; done
for kind in plain relaxed; do
    features="+atomics,+bulk-memory,+simd128,+nontrapping-fptoint"
    [ $kind = relaxed ] && features="$features,+relaxed-simd"
    RUSTFLAGS="-C target-feature=$features $link" cargo +nightly build --lib --profile web -Z build-std=std,panic_abort \
        --target wasm32-unknown-unknown --target-dir target/web-$kind
    cp target/web-$kind/wasm32-unknown-unknown/web/flint.wasm web/flint-$kind.wasm
done
ls -l web/*.wasm
