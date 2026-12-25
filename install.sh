#!/bin/sh
# Install the latest oxmpeg release for this machine.
#
#   curl -fsSL https://raw.githubusercontent.com/hakergeniusz/oxmpeg/main/install.sh | sh
#
# Environment variables:
#   OXMPEG_VERSION            Pin a release tag (default: latest)
#   OXMPEG_INSTALL_DIR        Install directory (default: $HOME/.local/bin)
#   OXMPEG_ASSET              Override the asset filename (for testing)
#   OXMPEG_DRY_RUN            Set to 1 to print the plan without downloading
#   OXMPEG_ALLOW_NO_CHECKSUM  Set to 1 to install when no .sha256 is published
#   OXMPEG_LIBC               Linux libc override: musl or gnu (auto-detected)

set -eu
# pipefail is not POSIX; enable it when the running shell supports it.
if (set -o pipefail 2>/dev/null); then
    set -o pipefail
fi

REPO="hakergeniusz/oxmpeg"
API_BASE="https://api.github.com/repos/${REPO}/releases"
RELEASE_BASE="https://github.com/${REPO}/releases"
DRY_RUN="${OXMPEG_DRY_RUN:-0}"

info() { printf 'oxmpeg: %s\n' "$*"; }
warn() { printf 'oxmpeg: warning: %s\n' "$*" >&2; }
die() { printf 'oxmpeg: error: %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<'EOF'
Usage: install.sh [options]

Downloads the latest oxmpeg release for your OS and architecture and installs
its binaries into $HOME/.local/bin. No sudo is used.

Options:
  -h, --help     Show this help and exit
      --dry-run  Print the detected platform, asset and install plan

Environment variables:
  OXMPEG_VERSION            Pin a release tag, e.g. v0.5.0
  OXMPEG_INSTALL_DIR        Install directory (default: $HOME/.local/bin)
  OXMPEG_ASSET              Override the asset filename (for testing)
  OXMPEG_DRY_RUN            Set to 1 for a dry run
  OXMPEG_ALLOW_NO_CHECKSUM  Set to 1 to install when no .sha256 is published
  OXMPEG_LIBC               Linux libc override: musl or gnu (auto-detected)

One-liner:
  curl -fsSL https://raw.githubusercontent.com/hakergeniusz/oxmpeg/main/install.sh | sh
EOF
}

for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
        --dry-run) DRY_RUN=1 ;;
        *) die "unknown option: $arg (try --help)" ;;
    esac
done

command -v curl >/dev/null 2>&1 || die "curl is required"
command -v tar >/dev/null 2>&1 || die "tar is required"
command -v install >/dev/null 2>&1 || die "install is required"

# Detect OS and architecture.
case "$(uname -s)" in
    Linux)  os_tag=linux ;;
    Darwin) os_tag=macos ;;
    MINGW*|MSYS*|CYGWIN*)
        die "Windows is not supported by this shell installer; get the .zip from ${RELEASE_BASE}/latest"
        ;;
    *) die "unsupported OS: $(uname -s) (supported: Linux, Darwin)" ;;
esac

case "$(uname -m)" in
    x86_64|amd64)   arch_tag=x86_64 ;;
    aarch64|arm64)  arch_tag=aarch64 ;;
    *) die "unsupported architecture: $(uname -m) (supported: x86_64, aarch64)" ;;
esac

detect_libc() {
    if [ -n "${OXMPEG_LIBC:-}" ]; then
        case "$OXMPEG_LIBC" in
            musl|gnu) printf '%s\n' "$OXMPEG_LIBC"; return 0 ;;
            *) die "invalid OXMPEG_LIBC: ${OXMPEG_LIBC} (supported: musl, gnu)" ;;
        esac
    fi
    [ "$os_tag" = linux ] || { printf 'gnu\n'; return 0; }
    # musl ldd reports "musl libc"; glibc ldd reports "GNU libc"/"GLIBC".
    # Check ldd first: a system can have a musl loader present (e.g. NixOS)
    # while still being a glibc host.
    if command -v ldd >/dev/null 2>&1; then
        ldd_ver=$(ldd --version 2>&1 || true)
        if printf '%s\n' "$ldd_ver" | grep -qi musl; then
            printf 'musl\n'
            return 0
        fi
        if printf '%s\n' "$ldd_ver" | grep -qi -e 'gnu libc' -e 'glibc'; then
            printf 'gnu\n'
            return 0
        fi
    fi
    # Fallback: musl dynamic loader is typically /lib/ld-musl-<arch>.so.1.
    for f in /lib/ld-musl-*.so.1; do
        if [ -e "$f" ]; then
            printf 'musl\n'
            return 0
        fi
    done
    printf 'gnu\n'
}

libc_tag=
if [ "$os_tag" = linux ]; then
    libc_tag=$(detect_libc)
fi

# Resolve tag_name and the published asset list in one GitHub API request.
api_url="${API_BASE}/latest"
if [ -n "${OXMPEG_VERSION:-}" ]; then
    api_url="${API_BASE}/tags/${OXMPEG_VERSION}"
fi
info "querying ${api_url}"
release_json=$(curl -fsSL --retry 3 "$api_url") \
    || die "could not fetch release metadata from ${api_url} (check network access, rate limits or OXMPEG_VERSION)"

tag=$(printf '%s\n' "$release_json" \
    | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
    | head -n 1)
[ -n "$tag" ] || die "no tag_name in release metadata from ${api_url}"
# Release tags are like v0.5.0 while asset filenames use 0.5.0.
version=${tag#v}
if [ -n "$libc_tag" ]; then
    info "release ${tag} for ${os_tag}-${arch_tag} (${libc_tag})"
else
    info "release ${tag} for ${os_tag}-${arch_tag}"
fi

# Derive the asset name. On Linux, prefer the build that matches the host libc:
# musl hosts get the musl asset (a glibc binary will not run on musl), glibc
# hosts prefer glibc with a musl fallback when glibc is not published.
if [ -n "${OXMPEG_ASSET:-}" ]; then
    asset=$OXMPEG_ASSET
else
    asset_names=$(printf '%s\n' "$release_json" \
        | sed -n 's/.*"name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
    if [ "$os_tag" = macos ]; then
        candidates="oxmpeg-${version}-macos-${arch_tag}.tar.gz"
    else
        case "$libc_tag" in
            musl)
                # No glibc fallback: a glibc binary cannot run on a musl host.
                candidates="oxmpeg-${version}-linux-${arch_tag}-musl.tar.gz"
                ;;
            *)
                candidates="oxmpeg-${version}-linux-${arch_tag}.tar.gz
oxmpeg-${version}-linux-${arch_tag}-musl.tar.gz"
                ;;
        esac
    fi
    asset=
    while IFS= read -r candidate; do
        [ -n "$candidate" ] || continue
        if printf '%s\n' "$asset_names" \
            | awk -v want="$candidate" '$0 == want { found = 1 } END { exit !found }'; then
            asset=$candidate
            break
        fi
    done <<EOF
$candidates
EOF
    if [ -z "$asset" ]; then
        if [ "$os_tag" = linux ] && [ "$libc_tag" = musl ]; then
            musl_candidate="oxmpeg-${version}-linux-${arch_tag}-musl.tar.gz"
            gnu_candidate="oxmpeg-${version}-linux-${arch_tag}.tar.gz"
            if printf '%s\n' "$asset_names" \
                | awk -v want="$gnu_candidate" '$0 == want { found = 1 } END { exit !found }'; then
                die "musl Linux detected for ${os_tag}-${arch_tag}, but no musl release asset is published for ${tag} (only ${gnu_candidate} is available). A glibc binary will not run on a musl host; install from source or use a glibc-based system. Set OXMPEG_ASSET to force a specific asset, or OXMPEG_LIBC=gnu to override detection (unsupported on musl)."
            fi
        fi
        die "no release asset for ${os_tag}-${arch_tag} in ${tag}; expected $(printf '%s' "$candidates" | tr '\n' ' '). See ${RELEASE_BASE}/latest"
    fi
fi

asset_url="${RELEASE_BASE}/download/${tag}/${asset}"
checksum_url="${asset_url}.sha256"
info "asset: ${asset}"

resolve_install_dir() {
    if [ -n "${OXMPEG_INSTALL_DIR:-}" ]; then
        install_dir=$OXMPEG_INSTALL_DIR
        return 0
    fi
    [ -n "${HOME:-}" ] || die "HOME is unset; set OXMPEG_INSTALL_DIR"
    install_dir=
    for candidate in "${HOME}/.local/bin" "${HOME}/bin" "/usr/local/bin"; do
        if [ -d "$candidate" ]; then
            if [ -w "$candidate" ]; then
                install_dir=$candidate
                return 0
            fi
            continue
        fi
        parent=$candidate
        while [ ! -d "$parent" ]; do
            parent=${parent%/*}
            [ -n "$parent" ] || parent=/
        done
        if [ -w "$parent" ]; then
            install_dir=$candidate
            return 0
        fi
    done
    return 1
}

if [ "$DRY_RUN" = 1 ]; then
    resolve_install_dir \
        || die "no writable install directory found; set OXMPEG_INSTALL_DIR"
    if [ -n "${OXMPEG_INSTALL_DIR:-}" ]; then
        if [ -d "$install_dir" ]; then
            [ -w "$install_dir" ] || die "install directory is not writable: ${install_dir}"
        else
            parent=$install_dir
            while [ ! -d "$parent" ]; do
                parent=${parent%/*}
                [ -n "$parent" ] || parent=/
            done
            [ -w "$parent" ] || die "cannot create install directory: ${install_dir}"
        fi
    fi
    if [ -n "${OXMPEG_ASSET:-}" ]; then
        info "dry run: would check asset exists: ${asset_url}"
    fi
    info "dry run: would download ${asset_url}"
    if [ "${OXMPEG_ALLOW_NO_CHECKSUM:-0}" = 1 ]; then
        info "dry run: would verify ${checksum_url} (or skip if missing because OXMPEG_ALLOW_NO_CHECKSUM=1)"
    else
        info "dry run: would require and verify ${checksum_url}"
    fi
    if [ -d "$install_dir" ]; then
        info "dry run: would install binaries into ${install_dir}"
    else
        info "dry run: would install binaries into ${install_dir} (would be created)"
    fi
    exit 0
fi

# Confirm an explicitly overridden asset exists before downloading it.
if [ -n "${OXMPEG_ASSET:-}" ]; then
    curl -fsSI --retry 2 "$asset_url" >/dev/null \
        || die "asset not found: ${asset_url}"
fi

# Choose a writable install directory without sudo.
resolve_install_dir \
    || die "no writable install directory found; set OXMPEG_INSTALL_DIR"
mkdir -p "$install_dir" || die "cannot create install directory: ${install_dir}"
[ -w "$install_dir" ] || die "install directory is not writable: ${install_dir}"

tmp=$(mktemp -d) || die "mktemp -d failed"
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

info "downloading ${asset_url}"
curl -fL --retry 3 -o "${tmp}/${asset}" "$asset_url" \
    || die "download failed: ${asset_url}"

# Verify the SHA-256 companion when the release publishes one.
if curl -fsSL --retry 2 -o "${tmp}/${asset}.sha256" "$checksum_url" 2>/dev/null; then
    sum_line=$(awk 'NF >= 1 { print $1; exit }' "${tmp}/${asset}.sha256")
    [ "${#sum_line}" -eq 64 ] || die "invalid checksum in ${checksum_url}"
    case "$sum_line" in
        *[!0-9a-fA-F]*) die "invalid checksum in ${checksum_url}" ;;
    esac
    printf '%s  %s\n' "$sum_line" "$asset" > "${tmp}/check.sha256"
    if command -v sha256sum >/dev/null 2>&1; then
        (cd "$tmp" && sha256sum -c check.sha256) \
            || die "checksum mismatch for ${asset}"
    elif command -v shasum >/dev/null 2>&1; then
        (cd "$tmp" && shasum -a 256 -c check.sha256) \
            || die "checksum mismatch for ${asset}"
    else
        die "sha256sum or shasum is required to verify ${checksum_url}"
    fi
    info "checksum verified"
else
    if [ "${OXMPEG_ALLOW_NO_CHECKSUM:-0}" = 1 ]; then
        warn "no checksum published at ${checksum_url}; skipping verification (OXMPEG_ALLOW_NO_CHECKSUM=1)"
    else
        die "no checksum published at ${checksum_url}; refusing to install unverified binary (set OXMPEG_ALLOW_NO_CHECKSUM=1 to override)"
    fi
fi

mkdir -p "${tmp}/extract" || die "could not create extraction directory"
tar xzf "${tmp}/${asset}" -C "${tmp}/extract" \
    || die "failed to extract ${asset}"

installed=0
install_file() {
    file=$1
    name=${file##*/}
    install -m 755 "$file" "${install_dir}/${name}" \
        || die "could not install ${name} into ${install_dir}"
    info "installed ${install_dir}/${name}"
    installed=$((installed + 1))
}

if [ -d "${tmp}/extract/bin" ]; then
    for file in "${tmp}/extract/bin"/*; do
        [ -f "$file" ] || continue
        install_file "$file"
    done
else
    for file in "${tmp}/extract"/*; do
        [ -f "$file" ] && [ -x "$file" ] || continue
        install_file "$file"
    done
    if [ "$installed" -eq 0 ]; then
        for file in "${tmp}/extract"/oxmpeg-*; do
            [ -f "$file" ] || continue
            install_file "$file"
        done
    fi
fi
[ "$installed" -gt 0 ] || die "no binaries found in ${asset}"

case ":${PATH:-}:" in
    *":${install_dir}:"*) ;;
    *) info "add ${install_dir} to your PATH if oxmpeg-cli is not found" ;;
esac
