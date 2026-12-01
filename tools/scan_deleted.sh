#!/usr/bin/env bash
# Look for the deleted project files (rm -rf ~/ on 2026-12-01) in the free space of the disk.
# READ-ONLY on this disk: it only reads the raw partition and writes to the folder you give,
# which must be on ANOTHER drive (USB stick / external disk), or it may overwrite what it looks for.
#
#     sudo systemctl stop fstrim.timer                  # first: the weekly TRIM would wipe free space for good
#     sudo bash tools/scan_deleted.sh /media/$USER/USBSTICK/recovered
#
# Step 1 counts how often lines that every project script contains appear on the raw disk,
# compared with the files that exist now: many more hits = deleted copies are still there.
# Step 2 saves 96 KB of raw disk around every hit into the folder (chunk_<offset>.txt); the
# Python files can be rebuilt from those pieces (ask Claude to go through the folder).
set -euo pipefail
OUT=${1:?usage: sudo bash tools/scan_deleted.sh /path/on/another/drive}
DEV=${DEV:-$(findmnt -no SOURCE /)}
REPO="$(cd "$(dirname "$0")/.." && pwd)"
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
mkdir -p "$OUT"
if [ "$(df --output=source "$OUT" | tail -1)" = "$DEV" ]; then
    echo "WARNING: $OUT is on the same partition ($DEV) as the deleted files."
    echo "Writing there can overwrite exactly what we are looking for. Use a USB stick or external disk."
    read -r -p "Continue anyway? [y/N] " a; [ "$a" = y ] || exit 1
fi

# Lines from the project's own code (all its scripts start like this) and names only the lost
# files and results used.
MARKERS=(
  'REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))'
  'eval_replan10'
  'recordings/line_v2'
  'recordings/pick_v3'
  'conveyor_line"'
  'def record_episode('
)
ARGS=(); for m in "${MARKERS[@]}"; do ARGS+=(-e "$m"); done

echo "Files that exist now with these lines (the baseline):"
grep -rlF "${ARGS[@]}" /home /tmp 2>/dev/null | grep -v -e '/\.venv' -e '/\.uv/' | wc -l

echo "Scanning $DEV for them (reads the whole partition; 10-30 minutes) ..."
grep -a -b -o -F "${ARGS[@]}" "$DEV" > "$OUT/hits.txt" || true
echo "hits on the raw disk: $(wc -l < "$OUT/hits.txt")"
cut -d: -f2- "$OUT/hits.txt" | sort | uniq -c | sort -rn

echo "Saving the disk around each hit ..."
BS=4096
last=-100
n=0
while IFS=: read -r off _; do
    blk=$((off / BS))
    [ $((blk - last)) -lt 16 ] && continue           # same neighbourhood as the last chunk
    last=$blk
    dd if="$DEV" of="$OUT/chunk_${off}.txt" bs=$BS skip=$((blk > 8 ? blk - 8 : 0)) count=24 status=none
    n=$((n + 1))
done < "$OUT/hits.txt"
chown -R "${SUDO_USER:-root}" "$OUT"
echo "saved $n chunks in $OUT"
