#!/usr/bin/env bash
set -euo pipefail

# Tests for install.sh (dry-run / platform selection). No network, no installs.
# Mocks: uname, ldd, curl. Cleans up its temp dir on exit.

ROOT=$(cd "$(dirname "$0")/.." && pwd)
INSTALL_SH="$ROOT/install.sh"

TMP=$(mktemp -d "${TMPDIR:-/tmp}/oxmpeg-install-test.XXXXXX")
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

passes=0
fails=0

fail() {
  echo "FAIL: $*" >&2
  fails=$((fails + 1))
}

pass() {
  echo "ok - $*"
  passes=$((passes + 1))
}

assert_contains() {
  local name=$1 haystack=$2 needle=$3
  if printf '%s\n' "$haystack" | grep -Fq -- "$needle"; then
    pass "$name"
  else
    fail "$name (missing: $needle)"
    printf '--- output ---\n%s\n--------------\n' "$haystack" >&2
  fi
}

assert_not_contains() {
  local name=$1 haystack=$2 needle=$3
  if printf '%s\n' "$haystack" | grep -Fq -- "$needle"; then
    fail "$name (unexpected: $needle)"
    printf '--- output ---\n%s\n--------------\n' "$haystack" >&2
  else
    pass "$name"
  fi
}

assert_exit() {
  local name=$1 expected=$2 actual=$3
  if [ "$actual" -eq "$expected" ]; then
    pass "$name"
  else
    fail "$name (expected exit $expected, got $actual)"
  fi
}

write_mock_bin() {
  local dir=$1 uname_s=$2 uname_m=$3 ldd_mode=$4
  mkdir -p "$dir"

  cat > "$dir/uname" <<EOF
#!/usr/bin/env bash
case "\${1:-}" in
  -s) echo "$uname_s" ;;
  -m) echo "$uname_m" ;;
  -o) echo "GNU/Linux" ;;
  *) echo "$uname_s" ;;
esac
EOF
  chmod +x "$dir/uname"

  # ldd mock. "gnu" prints glibc-like output; "musl" prints musl-like output;
  # "none" simulates missing ldd (but we still provide the command; tests that
  # need "no ldd" should not put this in PATH or use a shim that exits 127).
  cat > "$dir/ldd" <<'EOF'
#!/usr/bin/env bash
if [ "${MOCK_LDD_MODE:-gnu}" = "musl" ]; then
  if [ "${1:-}" = "--version" ]; then
    echo "musl libc (x86_64)" >&2
    echo "Version 1.2.4-git" >&2
    exit 1
  fi
  echo "ldd (musl libc)" >&2
  exit 1
fi
if [ "${1:-}" = "--version" ]; then
  echo "ldd (Ubuntu GLIBC 2.39-0ubuntu8.3) 2.39"
  echo "Copyright (C) 2024 Free Software Foundation, Inc."
  exit 0
fi
echo "/lib64/ld-linux-x86-64.so.2 => /usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"
exit 0
EOF
  chmod +x "$dir/ldd"

  # curl mock: returns a release JSON containing the assets we declare.
  # The JSON is minimal but matches the fields install.sh parses.
  cat > "$dir/curl" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
# Detect API metadata request vs other calls.
url=""
for arg in "$@"; do
  case "$arg" in
    https://api.github.com/*) url="$arg" ;;
  esac
done
if [ -z "$url" ]; then
  # Not an API call; fail loudly so tests don't silently do network-ish things.
  echo "mock curl: unexpected url: $*" >&2
  exit 22
fi
cat <<JSON
{
  "tag_name": "${MOCK_TAG:-v0.5.0}",
  "assets": [
    {"name": "oxmpeg-0.5.0-linux-x86_64.tar.gz"},
    {"name": "oxmpeg-0.5.0-linux-x86_64.tar.gz.sha256"},
    {"name": "oxmpeg-0.5.0-linux-x86_64-musl.tar.gz"},
    {"name": "oxmpeg-0.5.0-linux-x86_64-musl.tar.gz.sha256"},
    {"name": "oxmpeg-0.5.0-linux-aarch64.tar.gz"},
    {"name": "oxmpeg-0.5.0-linux-aarch64.tar.gz.sha256"},
    {"name": "oxmpeg-0.5.0-macos-x86_64.tar.gz"},
    {"name": "oxmpeg-0.5.0-macos-aarch64.tar.gz"}
  ]
}
JSON
EOF
  chmod +x "$dir/curl"
}

run_install() {
  local mockdir=$1; shift
  local home_dir="$TMP/home"
  mkdir -p "$home_dir/.local/bin"
  # Keep real coreutils/sh tools but prefer mocks for uname/ldd/curl.
  # Use env so "$@" KEY=VALUE pairs become environment variables (a bare
  # assignment from "$@" expansion would be parsed as a command name).
  env PATH="$mockdir:$PATH" \
    HOME="$home_dir" \
    OXMPEG_DRY_RUN=1 \
    "$@" \
    sh "$INSTALL_SH" --dry-run 2>&1
}

run_install_bash() {
  local mockdir=$1; shift
  local home_dir="$TMP/home"
  mkdir -p "$home_dir/.local/bin"
  env PATH="$mockdir:$PATH" \
    HOME="$home_dir" \
    OXMPEG_DRY_RUN=1 \
    "$@" \
    bash "$INSTALL_SH" --dry-run 2>&1
}

# --- syntax checks (required by task) ---
echo "== syntax checks =="
sh -n "$INSTALL_SH" && pass "sh -n install.sh"
bash -n "$INSTALL_SH" && pass "bash -n install.sh"

# --- x86_64 glibc -> gnu asset ---
echo "== x86_64 glibc =="
mock="$TMP/mock-x64-gnu"
write_mock_bin "$mock" Linux x86_64 gnu
out=$(run_install "$mock" MOCK_LDD_MODE=gnu) && rc=0 || rc=$?
assert_exit "x86_64 glibc exits 0" 0 "$rc"
assert_contains "x86_64 glibc selects gnu asset" "$out" "asset: oxmpeg-0.5.0-linux-x86_64.tar.gz"
assert_not_contains "x86_64 glibc does not select musl" "$out" "linux-x86_64-musl"

# --- x86_64 musl (Alpine-style ldd output) -> musl asset ---
echo "== x86_64 musl (ldd) =="
mock="$TMP/mock-x64-musl"
write_mock_bin "$mock" Linux x86_64 musl
out=$(run_install "$mock" MOCK_LDD_MODE=musl) && rc=0 || rc=$?
assert_exit "x86_64 musl exits 0" 0 "$rc"
assert_contains "x86_64 musl selects musl asset" "$out" "asset: oxmpeg-0.5.0-linux-x86_64-musl.tar.gz"
assert_contains "x86_64 musl reports musl libc" "$out" "(musl)"

# --- aarch64 gnu -> gnu asset ---
echo "== aarch64 glibc =="
mock="$TMP/mock-arm64-gnu"
write_mock_bin "$mock" Linux aarch64 gnu
out=$(run_install "$mock" MOCK_LDD_MODE=gnu) && rc=0 || rc=$?
assert_exit "aarch64 glibc exits 0" 0 "$rc"
assert_contains "aarch64 glibc selects gnu asset" "$out" "asset: oxmpeg-0.5.0-linux-aarch64.tar.gz"
assert_not_contains "aarch64 glibc does not select musl" "$out" "musl"

# --- aarch64 musl -> early clear error (no aarch64-musl asset) ---
echo "== aarch64 musl (no musl asset) =="
mock="$TMP/mock-arm64-musl"
write_mock_bin "$mock" Linux aarch64 musl
out=$(run_install "$mock" MOCK_LDD_MODE=musl) && rc=0 || rc=$?
assert_exit "aarch64 musl exits nonzero" 1 "$rc"
assert_contains "aarch64 musl explains no musl asset" "$out" "no musl release asset is published"
assert_contains "aarch64 musl names the platform" "$out" "linux-aarch64"
assert_contains "aarch64 musl warns glibc won't run" "$out" "will not run on a musl host"
assert_contains "aarch64 musl gives override hint" "$out" "OXMPEG_ASSET"
assert_not_contains "aarch64 musl does not claim install/download" "$out" "would download"

# --- OXMPEG_LIBC override: force musl on gnu host ---
echo "== OXMPEG_LIBC override =="
mock="$TMP/mock-override"
write_mock_bin "$mock" Linux x86_64 gnu
out=$(run_install "$mock" MOCK_LDD_MODE=gnu OXMPEG_LIBC=musl) && rc=0 || rc=$?
assert_exit "OXMPEG_LIBC=musl override exits 0" 0 "$rc"
assert_contains "OXMPEG_LIBC=musl selects musl asset" "$out" "asset: oxmpeg-0.5.0-linux-x86_64-musl.tar.gz"

# force gnu on musl host (override the other way)
out=$(run_install "$mock" MOCK_LDD_MODE=musl OXMPEG_LIBC=gnu) && rc=0 || rc=$?
assert_exit "OXMPEG_LIBC=gnu override exits 0" 0 "$rc"
assert_contains "OXMPEG_LIBC=gnu selects gnu asset" "$out" "asset: oxmpeg-0.5.0-linux-x86_64.tar.gz"

# invalid override
out=$(run_install "$mock" MOCK_LDD_MODE=gnu OXMPEG_LIBC=wat) && rc=0 || rc=$?
assert_exit "invalid OXMPEG_LIBC exits nonzero" 1 "$rc"
assert_contains "invalid OXMPEG_LIBC reports error" "$out" "invalid OXMPEG_LIBC"

# --- macOS unaffected (gnu preference irrelevant) ---
echo "== macOS =="
mock="$TMP/mock-macos"
write_mock_bin "$mock" Darwin arm64 gnu
out=$(run_install "$mock" MOCK_LDD_MODE=gnu) && rc=0 || rc=$?
assert_exit "macOS arm64 exits 0" 0 "$rc"
assert_contains "macOS arm64 selects macos asset" "$out" "asset: oxmpeg-0.5.0-macos-aarch64.tar.gz"
assert_not_contains "macOS does not mention linux" "$out" "linux-"

# --- x86_64 musl with real musl ldd mock -> musl asset (sh invocation) ---
echo "== x86_64 musl (real mock, sh) =="
mock="$TMP/mock-x64-musl-real-sh"
write_mock_bin "$mock" Linux x86_64 musl
out=$(run_install "$mock" MOCK_LDD_MODE=musl) && rc=0 || rc=$?
assert_exit "x86_64 musl (sh) exits 0" 0 "$rc"
assert_contains "x86_64 musl (sh) selects musl asset" "$out" "asset: oxmpeg-0.5.0-linux-x86_64-musl.tar.gz"
assert_contains "x86_64 musl (sh) reports musl libc" "$out" "(musl)"

# --- x86_64 musl with real musl ldd mock -> musl asset (bash invocation) ---
echo "== x86_64 musl (real mock, bash) =="
mock="$TMP/mock-x64-musl-real-bash"
write_mock_bin "$mock" Linux x86_64 musl
out=$(run_install_bash "$mock" MOCK_LDD_MODE=musl) && rc=0 || rc=$?
assert_exit "x86_64 musl (bash) exits 0" 0 "$rc"
assert_contains "x86_64 musl (bash) selects musl asset" "$out" "asset: oxmpeg-0.5.0-linux-x86_64-musl.tar.gz"
assert_contains "x86_64 musl (bash) reports musl libc" "$out" "(musl)"

echo ""
echo "results: $passes passed, $fails failed"
[ "$fails" -eq 0 ]
