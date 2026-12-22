#!/usr/bin/env bash
# Builds LinuxDJ-<arch>.AppImage from linuxdj.py (keep both files together).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

if command -v apt-get >/dev/null; then
    sudo apt-get update
    sudo apt-get install -y ffmpeg python3-tk python3-venv libportaudio2 binutils wget
fi

ARCH=$(uname -m)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

python3 -m venv "$WORK/venv"
"$WORK/venv/bin/pip" install pyinstaller numpy scipy sounddevice mido python-rtmidi

PORTAUDIO=$(/sbin/ldconfig -p | awk '/libportaudio\.so\.2/ {print $NF; exit}')

"$WORK/venv/bin/pyinstaller" --noconfirm --name linuxdj \
    --distpath "$WORK/dist" --workpath "$WORK/build" --specpath "$WORK" \
    --hidden-import mido.backends.rtmidi --copy-metadata mido \
    --add-binary "$(command -v ffmpeg):." \
    --add-binary "$PORTAUDIO:." \
    linuxdj.py

APPDIR="$WORK/LinuxDJ.AppDir"
mkdir -p "$APPDIR/usr/bin"
cp -a "$WORK/dist/linuxdj/." "$APPDIR/usr/bin/"

cat > "$APPDIR/AppRun" <<'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
export PATH="$HERE/usr/bin/_internal:$PATH"
exec "$HERE/usr/bin/linuxdj" "$@"
EOF
chmod +x "$APPDIR/AppRun"

cat > "$APPDIR/linuxdj.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=LinuxDJ
Exec=linuxdj
Icon=linuxdj
Categories=AudioVideo;Audio;
EOF

cat > "$APPDIR/linuxdj.svg" <<'EOF'
<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256">
<circle cx="128" cy="128" r="120" fill="#222"/>
<circle cx="128" cy="128" r="40" fill="#e33"/>
</svg>
EOF

wget -O "$WORK/appimagetool" \
    "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-$ARCH.AppImage"
chmod +x "$WORK/appimagetool"
ARCH=$ARCH "$WORK/appimagetool" --appimage-extract-and-run "$APPDIR" "LinuxDJ-$ARCH.AppImage"

echo "Done: $PWD/LinuxDJ-$ARCH.AppImage"
