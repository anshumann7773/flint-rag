#!/bin/bash
# Gets the three models into models/. The two search models are published as PyTorch weights, and
# Flint makes its own smaller files from them. Give "search" to leave out the language model (639 MB).
set -e
cd "$(dirname "$0")/.."
mkdir -p models web/models

get() { # repository, revision, file, target, sha256
    [ -f "$4" ] && return
    mkdir -p "$(dirname "$4")"
    echo "Getting $1/$3"
    curl -fL --retry 3 --progress-bar -o "$4.part" "https://huggingface.co/$1/resolve/$2/$3"
    echo "$5  $4.part" | shasum -a 256 -c - > /dev/null || { echo "$1/$3 is not the expected file"; exit 1; }
    mv "$4.part" "$4"
}

make() { # repository, revision, target, sha256 of the weights, sha256 of the settings
    [ -f "$3" ] && return
    parts="models/parts/$(basename "$3" .gguf)"
    get "$1" "$2" model.safetensors "$parts/model.safetensors" "$4"
    get "$1" "$2" config.json "$parts/config.json" "$5"
    get "$1" "$2" vocab.txt "$parts/vocab.txt" 07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3
    cargo run --release --quiet --bin check -- convert "$parts" "$3"
}

make BAAI/bge-small-en-v1.5 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a models/bge-small-q8.gguf \
    3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad \
    094f8e891b932f2000c92cfc663bac4c62069f5d8af5b5278c4306aef3084750
make cross-encoder/ms-marco-MiniLM-L6-v2 233902d25c440f23af6f7d6e94d2946bac0bee0a models/minilm-q8.gguf \
    821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae \
    380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc
cp models/bge-small-q8.gguf models/minilm-q8.gguf web/models/
[ "$1" = search ] || get Qwen/Qwen3-0.6B-GGUF 23749fefcc72300e3a2ad315e1317431b06b590a Qwen3-0.6B-Q8_0.gguf \
    models/qwen3-0.6b-q8.gguf 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031
