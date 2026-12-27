#!/bin/sh
# Take every time of episode 15: film/serve-time.json, serve-time-four.json, gap-15.json, gap-15-four.json, and three
# rows of film/pace.json. It waits for a quiet GPU and starts again until nothing is provisional; what was measured in a
# good moment is kept in out/serve. Stop it at any time and start it again: it goes on where it was.
#   sh examples/serve/measure.sh <model folder> <4-bit folder>
set -e
model=$1 four=$2
[ -f "$model/config.json" ] && [ -f "$four/config.json" ] || { echo "two model folders, please"; exit 1; }
cd "$(dirname "$0")/../.."
cargo build --release --examples

# until_good <file> <example and its words...>
until_good() {
    file=$1; shift
    until [ -f "$file" ] && ! grep -q '"provisional":true' "$file"; do
        example=$1
        echo "$(date '+%H:%M') $file"
        (shift; cargo run --release --example "$example" -- "$@")
    done
}
until_good film/serve-time-four.json serve time "$four"
until_good film/serve-time.json serve time "$model"
until_good film/gap-15.json gap "$model" 15
until_good film/gap-15-four.json gap "$four" 9 15

# pace saves a row only if it counts. The small model, then FP32, then writing with 4 bits.
rows() { grep -c '"episode":15,' film/pace.json || true; }
while [ "$(rows)" -lt 1 ]; do cargo run --release --example pace -- 15 save; done
while [ "$(rows)" -lt 2 ]; do cargo run --release --example pace -- 15 "$model" save; done
while [ "$(rows)" -lt 3 ]; do cargo run --release --example pace -- 15 "$model" "$four" save; done
echo "everything is measured"
