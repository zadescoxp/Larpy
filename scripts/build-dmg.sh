#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
version=$(.venv/bin/python -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')
release="$PWD/dist/release"
image="$release/Larpy-$version-arm64.dmg"
mkdir -p "$release"
if [ -e "$image" ]; then
    echo "Already exists: $image" >&2
    exit 1
fi
LARPY_PORTABLE_BUILD=1 LARPY_DIST="$PWD/dist/portable" sh scripts/build-mac.sh
app=dist/portable/Larpy.app
/usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString $version" "$app/Contents/Info.plist"
codesign --force --sign - "$app"
codesign --verify --deep --strict "$app"
test ! -e "$app/Contents/Resources/larpy/mlx-python.txt"
stage=$(mktemp -d "$PWD/build/dmg.XXXXXX")
ditto "$app" "$stage/Larpy.app"
ln -s /Applications "$stage/Applications"
hdiutil create -volname Larpy -srcfolder "$stage" -format UDZO "$image"
hdiutil verify "$image"
