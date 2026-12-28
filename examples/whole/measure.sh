#!/bin/sh
# Take every time of episode 16: film/whole-time.json, gap-16.json, gap-16-four.json, three rows of film/pace.json, and
# then the table of all episodes. It waits for a quiet GPU and starts again until nothing is provisional; what was
# measured in a good moment is kept in out/serve and out/replay. Stop it at any time and start it again: it goes on
# where it was. The times of episodes 12 to 15 have commands of their own, and the table shows what is still missing.
#   sh examples/whole/measure.sh <model folder> <4-bit folder>
# TURN is put before every command that uses the GPU, for a machine that is shared.
set -e
model=$1 four=$2
[ -f "$model/config.json" ] && [ -f "$four/config.json" ] || { echo "two model folders, please"; exit 1; }
cd "$(dirname "$0")/../.."
cargo build --release --examples
bin="${CARGO_TARGET_DIR:-target}/release/examples"

# until_good <file> <example and its words...>
until_good() {
    file=$1 example=$2; shift 2
    until [ -f "$file" ] && ! grep -q '"provisional":true' "$file"; do
        echo "$(date '+%H:%M') $file"
        $TURN "$bin/$example" "$@"
    done
}
until_good film/whole-time.json whole time "$model" "$four"
until_good film/gap-16.json replay strip "$model" 16
until_good film/gap-16-four.json replay strip "$four" 16

# pace saves a row only if it counts, and says so with its code. The small model, then FP32, then writing with 4 bits.
rows() { grep -c '"episode":16,' film/pace.json || true; }
while [ "$(rows)" -lt 1 ]; do $TURN "$bin/pace" 16 save || true; done
while [ "$(rows)" -lt 2 ]; do $TURN "$bin/pace" 16 "$model" save || true; done
while [ "$(rows)" -lt 3 ]; do $TURN "$bin/pace" 16 "$model" "$four" save || true; done
"$bin/whole" table
echo "everything is measured"
