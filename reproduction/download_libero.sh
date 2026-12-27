#!/usr/bin/env bash
# Download the six public Roll-JEPA LIBERO archives into a Linux filesystem.
# Run from WSL/Linux; Windows paths need to be translated by the caller.
set -euo pipefail

BASE="${BASE:-/home/chunde/datasets/roll-jepa}"
DOWNLOADS="$BASE/downloads"
BASE_URL="https://modelscope.cn/models/yangfan97/roll_jepa_libero/resolve/master"
JOBS="${JOBS:-3}"
mkdir -p "$DOWNLOADS"

cat >"$DOWNLOADS/.sha256" <<'SUMS'
401c8f8686358eeee8983e57011455620563edd559052649fd7d3664ba38dd16  LIBERO-master.zip
619b38494d24fccc09421db5dfef27e23ad3be3c7afd18c3abddd58da862eda4  libero_10.zip
c1453994dd80b21982f3df563a1692f0327813942e03e94c74fae01ad288fa78  libero_goal.zip
0536e7a0daaa53a90c9954870bce205090e404cea25de01d8168dee5d7923554  libero_object.zip
50477ebb383a488f2ded9779c322ccd270ce00cea6506ec703d95283ca1a6f26  libero_render_support.zip
965a2256b6ab457baf0952e776092cfc7b02bd8717c60aff0c1833f383caff9d  libero_spatial.zip
SUMS

fetch() {
  local name="$1"
  local target="$DOWNLOADS/$name"
  local expected
  expected="$(awk -v name="$name" '$2 == name {print $1}' "$DOWNLOADS/.sha256")"
  if [[ -f "$target" ]] && echo "$expected  $target" | sha256sum -c - >/dev/null 2>&1; then
    echo "[skip] $name already verified"
    return
  fi
  echo "[fetch] $name"
  curl --fail --location --retry 15 --retry-all-errors --retry-delay 5 \
    --continue-at - --output "$target.part" "$BASE_URL/$name"
  echo "$expected  $target.part" | sha256sum -c -
  mv "$target.part" "$target"
  echo "[ok] $name"
}

max_active="$JOBS"
while read -r _ name; do
  [[ -z "${name:-}" ]] && continue
  while (( $(jobs -rp | wc -l) >= max_active )); do
    wait -n
  done
  fetch "$name" &
done <"$DOWNLOADS/.sha256"
wait
echo "[done] archives in $DOWNLOADS"
