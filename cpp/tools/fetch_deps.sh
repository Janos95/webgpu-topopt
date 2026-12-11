#!/usr/bin/env bash
# Fetches the pinned third-party dependencies of the frontends into cpp/third_party/ (gitignored; nothing here is
# committed). The topopt library itself needs none of this, only WebGPU headers: see cpp/README.md.
#
#   tools/fetch_deps.sh [component ...]        default: dawn ninja
#     dawn        prebuilt Dawn (WebGPU for the native frontends and tools), Linux x86_64
#     dawn-ref    the Dawn revision that the fingerprints in cpp/tests/golden were made with (the one the Node package
#                 webgpu@0.6.2 is built from): needed for cpp/tests/check.sh and the scripts in cpp/tools/migration
#     ninja       ninja build tool (skip if you have one)
#     emscripten  emsdk + the emdawnwebgpu package of the pinned Dawn release (for the web page)
#     glfw        GLFW 3.4 built from source for the windowed frontend; without root this first downloads the X11 /
#                 Wayland development headers as .deb files and unpacks them locally (with root, simply install
#                 libglfw3-dev and skip this)
#     all         everything
# Every download is checked against the SHA-256 recorded below. To move to a newer Dawn, change the tag and the
# checksums together and rerun the comparison scripts (see README).
set -euo pipefail

DAWN_TAG=v20261209.214942
DAWN_REV=a7b7e01214203c12146cd6e136360edc20ef8bda
DAWN_SHA256=7e8f115a3b5071d3f16f56009270889631bc32d94f13678eee859cf5359e71af
DAWN_REF_TAG=v20260911.162847   # = third_party/dawn of dawn-gpu/node-webgpu at 0.6.2
DAWN_REF_REV=80ee0043018a51532ea0fa2e77496cc66634157e
DAWN_REF_SHA256=e7362b968d967d15d30871ed46cd0ff6237d8cc7964d9ca6713a7df886246c45
EMDAWNWEBGPU_SHA256=b150acdd770b5376c4a552818518701c0713385119dc3fdd1b9a52669ac6ecec
EMSDK_VERSION=5.0.6             # the release the pinned emdawnwebgpu was tested against
EMSDK_COMMIT=948c31acd3f369a5da276e33ab2ed57108c165e5
GLFW_VERSION=3.4
GLFW_SHA256=b5ec004b2712fd08e8861dc271428f048775200a2df719ccf575143ba749a3e9
NINJA_VERSION=1.13.2
NINJA_SHA256=5749cbc4e668273514150a80e387a957f933c6ed3f5f11e03fb30955e2bbead6

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP="$ROOT/third_party"
DL="$TP/dl"
mkdir -p "$DL"

die() { echo "fetch_deps: $*" >&2; exit 1; }
need_linux_x64() { [ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || die "$1: only a Linux x86_64 binary is pinned here. Point CMake at your own Dawn (-DDawn_DIR=...) or build Dawn from source, see cpp/README.md."; }
# download <url> <file> <sha256>
download() {
  local url="$1" file="$2" sha="$3"
  if [ ! -f "$file" ] || ! echo "$sha  $file" | sha256sum -c --quiet - 2>/dev/null; then
    echo "downloading $url"
    curl -fL --retry 3 -o "$file.part" "$url"
    mv "$file.part" "$file"
  fi
  echo "$sha  $file" | sha256sum -c --quiet - || die "checksum mismatch for $file"
}

fetch_dawn() {  # <tag> <rev> <sha256> [make default]
  local tag="$1" rev="$2" sha="$3" dir="$TP/dawn-$1"
  need_linux_x64 dawn
  download "https://github.com/google/dawn/releases/download/$tag/Dawn-$rev-ubuntu-latest-Release.tar.gz" "$DL/Dawn-$rev-ubuntu-latest-Release.tar.gz" "$sha"
  if [ ! -f "$dir/lib64/libwebgpu_dawn.a" ]; then
    rm -rf "$dir"; mkdir -p "$dir"
    tar -xzf "$DL/Dawn-$rev-ubuntu-latest-Release.tar.gz" -C "$dir" --strip-components=1
  fi
  if [ "${4:-}" = default ]; then ln -sfn "dawn-$tag" "$TP/dawn"; fi
  echo "Dawn $tag ($rev) in $dir"
}

fetch_ninja() {
  need_linux_x64 ninja
  mkdir -p "$TP/tools"
  download "https://github.com/ninja-build/ninja/releases/download/v$NINJA_VERSION/ninja-linux.zip" "$DL/ninja-linux-$NINJA_VERSION.zip" "$NINJA_SHA256"
  unzip -qo "$DL/ninja-linux-$NINJA_VERSION.zip" -d "$TP/tools"
  echo "ninja $("$TP/tools/ninja" --version) in $TP/tools"
}

fetch_emscripten() {
  download "https://github.com/google/dawn/releases/download/$DAWN_TAG/emdawnwebgpu_pkg-$DAWN_TAG.zip" "$DL/emdawnwebgpu_pkg-$DAWN_TAG.zip" "$EMDAWNWEBGPU_SHA256"
  rm -rf "$TP/emdawnwebgpu"; mkdir -p "$TP/emdawnwebgpu"
  unzip -qo "$DL/emdawnwebgpu_pkg-$DAWN_TAG.zip" -d "$TP/emdawnwebgpu"
  if [ ! -d "$TP/emsdk/.git" ]; then git clone https://github.com/emscripten-core/emsdk.git "$TP/emsdk"; fi
  git -C "$TP/emsdk" fetch --quiet --tags origin
  git -C "$TP/emsdk" checkout --quiet "$EMSDK_COMMIT"   # the commit of tag $EMSDK_VERSION; emsdk verifies what it downloads
  "$TP/emsdk/emsdk" install "$EMSDK_VERSION"
  "$TP/emsdk/emsdk" activate "$EMSDK_VERSION"
  echo "emsdk $EMSDK_VERSION in $TP/emsdk (source $TP/emsdk/emsdk_env.sh), emdawnwebgpu $DAWN_TAG in $TP/emdawnwebgpu"
}

fetch_glfw() {
  local sys="$TP/sysroot" cmake_args=()
  if ! pkg-config --exists x11 xrandr xinerama xcursor xi 2>/dev/null; then
    # no X11 development files on this system: unpack the distribution's -dev packages locally (no root needed;
    # apt verifies them against the signed package index)
    need_linux_x64 "glfw (local X11 headers)"
    command -v apt-get >/dev/null || die "glfw: X11 development headers are missing and this is not a Debian/Ubuntu system; install them (libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev) or a GLFW package"
    mkdir -p "$TP/debs"
    (cd "$TP/debs" && apt-get download libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev libxext-dev libxrender-dev libxfixes-dev \
      x11proto-dev libxkbcommon-dev libwayland-dev libwayland-bin wayland-protocols libxcb1-dev libxau-dev libxdmcp-dev xtrans-dev)
    rm -rf "$sys"; mkdir -p "$sys"
    for d in "$TP"/debs/*.deb; do dpkg -x "$d" "$sys"; done
    # the unpacked lib*.so links point at runtime libraries that live in the real system
    local libdir="$sys/usr/lib/x86_64-linux-gnu"
    for l in "$libdir"/*.so; do
      if [ -L "$l" ] && [ ! -e "$l" ]; then
        local t; t="$(basename "$(readlink "$l")")"
        [ -e "/usr/lib/x86_64-linux-gnu/$t" ] && ln -sfn "/usr/lib/x86_64-linux-gnu/$t" "$l"
      fi
    done
    cmake_args+=("-DCMAKE_PREFIX_PATH=$sys/usr" "-DCMAKE_LIBRARY_ARCHITECTURE=x86_64-linux-gnu" "-DCMAKE_C_FLAGS=-I$sys/usr/include"
                 "-DWAYLAND_SCANNER_EXECUTABLE=$sys/usr/bin/wayland-scanner")
    export PKG_CONFIG_PATH="$libdir/pkgconfig:$sys/usr/share/pkgconfig" PKG_CONFIG_SYSROOT_DIR="$sys"
  fi
  download "https://github.com/glfw/glfw/releases/download/$GLFW_VERSION/glfw-$GLFW_VERSION.zip" "$DL/glfw-$GLFW_VERSION.zip" "$GLFW_SHA256"
  rm -rf "$TP/glfw-$GLFW_VERSION" "$TP/glfw-build"
  unzip -qo "$DL/glfw-$GLFW_VERSION.zip" -d "$TP"
  local gen=()
  if [ -x "$TP/tools/ninja" ]; then gen=(-G Ninja "-DCMAKE_MAKE_PROGRAM=$TP/tools/ninja"); fi
  cmake -S "$TP/glfw-$GLFW_VERSION" -B "$TP/glfw-build" "${gen[@]}" -DCMAKE_BUILD_TYPE=Release -DGLFW_BUILD_EXAMPLES=OFF -DGLFW_BUILD_TESTS=OFF \
    -DGLFW_BUILD_DOCS=OFF -DGLFW_BUILD_X11=ON -DGLFW_BUILD_WAYLAND=ON "-DCMAKE_INSTALL_PREFIX=$TP/glfw" "${cmake_args[@]}" >/dev/null
  cmake --build "$TP/glfw-build" >/dev/null
  cmake --install "$TP/glfw-build" >/dev/null
  echo "GLFW $GLFW_VERSION in $TP/glfw"
}

[ $# -gt 0 ] || set -- dawn ninja
for c in "$@"; do
  case "$c" in
    dawn) fetch_dawn "$DAWN_TAG" "$DAWN_REV" "$DAWN_SHA256" default ;;
    dawn-ref) fetch_dawn "$DAWN_REF_TAG" "$DAWN_REF_REV" "$DAWN_REF_SHA256" ;;
    ninja) fetch_ninja ;;
    emscripten) fetch_emscripten ;;
    glfw) fetch_glfw ;;
    all) "$0" dawn dawn-ref ninja emscripten glfw ;;
    *) die "unknown component '$c' (dawn, dawn-ref, ninja, emscripten, glfw, all)" ;;
  esac
done
