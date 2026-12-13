#!/bin/sh
# Run from the repository root after the Release build and tests.
set -eu
version=$(build/irodori-ane --version | awk '{print $2}')
test -n "$version"
name=irodori-ane-$version-macos-arm64
out=build-release
mkdir -p "$out"
stage=$(mktemp -d "$out/stage.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
cmake --install build --prefix "$stage/$name" --config Release
bin="$stage/$name/bin/irodori-ane"
test "$(lipo -archs "$bin")" = arm64
strip -x "$bin"
if strings "$bin" | grep -q '/Users/'; then
    echo "Unexpected local path in release binary" >&2
    exit 1
fi
if [ -n "${SIGN_IDENTITY:-}" ]; then
    codesign --force --options runtime --timestamp --sign "$SIGN_IDENTITY" "$bin"
else
    codesign --force --sign - "$bin"
fi
codesign --verify --strict "$bin"
"$bin" --version
COPYFILE_DISABLE=1 tar -czf "$out/$name.tar.gz" -C "$stage" "$name"
(cd "$out" && shasum -a 256 "$name.tar.gz" | tee "$name.tar.gz.sha256")
