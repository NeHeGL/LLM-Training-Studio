#!/bin/sh
# LLM Training Studio: setup for Linux. "sh setup.sh" for the menu, or name what you want: sh setup.sh app | web | install | build | shortcuts
# It prepares what is needed the first time. Tested on Ubuntu.
cd "$(dirname "$0")" || exit 1

build() (
set -e
# missing system packages are installed with apt (Ubuntu, Debian, Mint); sudo asks for your password
if command -v apt-get >/dev/null 2>&1; then
    need=""
    command -v objdump >/dev/null 2>&1 || need="$need binutils"
    if [ -n "$need" ]; then
        echo "Installing:$need"
        sudo apt-get install -y $need || echo "Could not install. Run: sudo apt update && sudo apt install$need"
    fi
fi
if ! command -v uv >/dev/null 2>&1; then
    export PATH="$HOME/.local/bin:$PATH"
    if ! command -v uv >/dev/null 2>&1; then
        echo "Installing uv (it fetches Python and the packages) ..."
        { curl -LsSf https://astral.sh/uv/install.sh || wget -qO- https://astral.sh/uv/install.sh; } | sh
    fi
    command -v uv >/dev/null 2>&1 || { echo "uv could not be installed. See https://docs.astral.sh/uv/"; exit 1; }
fi
uv run --no-project --python 3.12 build_standalone.py "$@"
)

do_app() {
bash start_app.sh
}

do_web() {
bash start_web.sh
}

do_install() {
bash install.sh
}

do_shortcuts() {
[ -x "dist/LLM-Training-Studio" ] || build || return 1
for dir in "${SETUP_SHORTCUT_DIR:-$HOME/.local/share/applications}" "${SETUP_SHORTCUT_DIR:-$HOME/Desktop}"; do
    mkdir -p "$dir"
    printf '[Desktop Entry]\nType=Application\nName=LLM Training Studio\nExec="%s"\nPath=%s\nIcon=%s\nTerminal=false\n' \
        "$PWD/dist/LLM-Training-Studio" "$PWD" "$PWD/icon.png" > "$dir/LLM Training Studio.desktop"
    chmod 755 "$dir/LLM Training Studio.desktop"
done
echo "Shortcuts added."
}

DO="$1"
if [ -z "$DO" ]; then
    printf '\n  LLM Training Studio\n\n'
    echo '    1. Start app'
    echo '    2. Start web'
    echo '    3. Install or repair'
    echo '    4. Build the program'
    echo '    5. Add to the applications menu and desktop'
    printf '\n  Pick a number, or Enter to quit: '
    read -r n
    case "$n" in
        1) DO=app ;;
        2) DO=web ;;
        3) DO=install ;;
        4) DO=build ;;
        5) DO=shortcuts ;;
        *) exit 0 ;;
    esac
fi
case "$DO" in
    app) do_app ;;
    web) do_web ;;
    install) do_install ;;
    build) shift; build "$@" ;;
    shortcuts) do_shortcuts ;;
    *) echo "Use: sh setup.sh app | web | install | build | shortcuts"; exit 2 ;;
esac
