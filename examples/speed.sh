#!/bin/sh
# Measure the speeds of an episode again. Writes film/cache.json and film/pace.json, nothing else.
#   sh examples/speed.sh 3        wait for a quiet GPU; pace.json changes only if the numbers count
#   sh examples/speed.sh 3 now    do not wait; whatever was disturbed is marked provisional
set -e
cd "$(dirname "$0")/.."
cargo run --release --example assemble -- cache $2
cargo run --release --example pace -- "$1" save $2
