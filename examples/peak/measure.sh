#!/bin/sh
# Take every time of episode 13: film/peak-step.json, gap-13.json, and two rows of film/pace.json. It waits for a quiet
# GPU and starts again until nothing is provisional; what was measured in a good moment is kept in out/replay (peak-*).
# Stop it at any time and start it again: it goes on where it was.
#   sh examples/peak/measure.sh <model folder>
set -e
model=$1
[ -f "$model/config.json" ] || { echo "the model folder, please"; exit 1; }
cd "$(dirname "$0")/../.."
cargo build --release --examples

# until_good <file> <words for the example...>
until_good() {
    file=$1; shift
    until [ -f "$file" ] && ! grep -q '"provisional":true' "$file"; do
        echo "$(date '+%H:%M') $file"
        cargo run --release --example peak -- "$@"
    done
}
until_good film/peak-step.json ladder "$model"
until_good film/gap-13.json strip "$model"

# pace saves a row only if it counts. The small model, then FP32: writing must not have become slower.
rows() { grep -c '"episode":13,' film/pace.json || true; }
while [ "$(rows)" -lt 1 ]; do cargo run --release --example pace -- 13 save || true; done
while [ "$(rows)" -lt 2 ]; do cargo run --release --example pace -- 13 "$model" save || true; done
echo "everything is measured"
