#!/bin/sh
# Take every time of episode 12: film/replay-token.json, replay-step.json, gap-12.json, gap-12-four.json, and three rows
# of film/pace.json. It waits for a quiet GPU and starts again until nothing is provisional; what was measured in a good
# moment is kept in out/replay. Stop it at any time and start it again: it goes on where it was.
#   sh examples/replay/measure.sh <model folder> <4-bit folder>
set -e
model=$1 four=$2
[ -f "$model/config.json" ] && [ -f "$four/config.json" ] || { echo "two model folders, please"; exit 1; }
cd "$(dirname "$0")/../.."
cargo build --release --examples

# until_good <file> <words for the example...>
until_good() {
    file=$1; shift
    until [ -f "$file" ] && ! grep -q '"provisional":true' "$file"; do
        echo "$(date '+%H:%M') $file"
        cargo run --release --example replay -- "$@"
    done
}
until_good film/replay-token.json token "$model" "$four"
until_good film/replay-step.json step "$model"
until_good film/gap-12.json strip "$model"
until_good film/gap-12-four.json strip "$four"

# pace saves a row only if it counts. The small model, then FP32, then writing with 4 bits.
rows() { grep -c '"episode":12,' film/pace.json || true; }
while [ "$(rows)" -lt 1 ]; do cargo run --release --example pace -- 12 save || true; done
while [ "$(rows)" -lt 2 ]; do cargo run --release --example pace -- 12 "$model" save || true; done
while [ "$(rows)" -lt 3 ]; do cargo run --release --example pace -- 12 "$model" "$four" save || true; done
echo "everything is measured"
