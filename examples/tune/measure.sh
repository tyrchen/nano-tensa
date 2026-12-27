#!/bin/sh
# Everything of episode 14 that takes long or needs a clock: teach and judge (film/tune.json), the time of a step
# (film/tune-time.json), one token taken apart (film/gap-14.json), and a row of film/pace.json. Stop it at any time and
# start it again: it goes on where it was.
#   sh examples/tune/measure.sh <model folder> <4-bit folder> <answers folder of episode 5>
# TURN is put before every command that uses the GPU, for a machine that is shared.
set -e
model=$1 four=$2 answers=$3
[ -f "$model/config.json" ] && [ -f "$four/config.json" ] && [ -f "$answers/cases.json" ] || { echo "three folders, please"; exit 1; }
cd "$(dirname "$0")/../.."
cargo build --release --examples
bin="${CARGO_TARGET_DIR:-target}/release/examples"

# Four minutes at a time, so that others get their turn. Code 3 says: not done yet.
while :; do
    code=0; $TURN "$bin/tune" run "$model" "$four" "$answers" 4 || code=$?
    [ $code = 0 ] && break
    [ $code = 3 ] || exit $code
done
[ "$4" = "teach" ] && exit 0

until [ -f film/tune-time.json ] && ! grep -q '"provisional":true' film/tune-time.json; do
    $TURN "$bin/tune" time "$model" "$four"
done
until [ -f film/gap-14.json ] && ! grep -q '"provisional":true' film/gap-14.json; do
    $TURN "$bin/gap" "$model" 14
done
until [ "$(grep -c '"episode":14,' film/pace.json || true)" -ge 1 ]; do
    $TURN "$bin/pace" 14 "$model" save || true
done
echo "everything is measured"
