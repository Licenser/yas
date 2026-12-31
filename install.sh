#!/bin/sh
# Installs or updates yas from its latest GitHub release, without root rights.
#
#   curl -fsSL https://raw.githubusercontent.com/Licenser/yas/main/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/Licenser/yas/main/install.sh | sh -s -- --dir /opt/yas/bin
#
# Run it again to update; models and settings are not touched. The binary goes to --dir, else $YAS_INSTALL_DIR, else
# ~/.local/bin, and the licenses that ship with it to ${XDG_DATA_HOME:-~/.local/share}/yas. --version (or YAS_VERSION)
# installs that release instead of the latest. The download is checked against the .sha256 the release workflow
# publishes.
#
# When the folder is not in PATH, one line that adds it is appended to the profile of the shell in $SHELL (bash:
# ~/.bashrc, zsh: ~/.zshrc, fish: a file in conf.d, any other or none: ~/.profile), unless --no-modify-path is given.
# For bash the line also goes to ~/.bash_profile or ~/.bash_login when that file exists and does not load ~/.bashrc,
# because a login shell, such as one over SSH, then reads only that file. A line that is already there is not added
# again. The shell that ran this script cannot be changed from here, so the script
# ends with the line that puts yas in its PATH now.
#
# Exit codes: 0 installed, 1 a download, check or copy failed, 2 no release is built for this OS or processor,
# 64 an unknown or incomplete option.
set -eu

repo=https://github.com/Licenser/yas
dir=${YAS_INSTALL_DIR:-$HOME/.local/bin}
version=${YAS_VERSION:-}
modify_path=yes
from_latest=no
share=${XDG_DATA_HOME:-$HOME/.local/share}/yas

say() { printf 'yas: %s\n' "$*"; }
stop() { say "$1" >&2; exit "${2:-1}"; }
usage() {
    cat <<EOF
usage: install.sh [--dir <folder>] [--version <version>] [--no-modify-path]
  --dir <folder>       where to put yas (default: \$YAS_INSTALL_DIR, else ~/.local/bin)
  --version <version>  install this release instead of the latest, e.g. 0.3.8
  --no-modify-path     do not add the folder to PATH in the shell's profile
EOF
}

while [ $# -gt 0 ]; do
    case $1 in
        -d | --dir) [ $# -ge 2 ] || stop "$1 needs a folder" 64; dir=$2; shift ;;
        --dir=*) dir=${1#*=} ;;
        --version) [ $# -ge 2 ] || stop "$1 needs a version" 64; version=$2; shift ;;
        --version=*) version=${1#*=} ;;
        --no-modify-path) modify_path=no ;;
        -h | --help) usage; exit 0 ;;
        *) usage >&2; stop "unknown option $1" 64 ;;
    esac
    shift
done
[ -n "$dir" ] || stop "the install folder is empty" 64
# The folder ends up in PATH and in a profile, where a relative one would mean something else in every other folder.
# A quoted --dir "~/x" reaches here unexpanded; that literal tilde is what these match.
# shellcheck disable=SC2088
case $dir in
    "~") dir=$HOME ;;
    "~/"*) dir=$HOME/${dir#"~/"} ;;
    /*) ;;
    *) dir=$PWD/$dir ;;
esac
[ "$dir" = / ] || dir=${dir%/}

[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || stop "releases are built for x86_64 Linux only; see $repo#build-it-yourself" 2
for tool in curl tar sha256sum; do command -v "$tool" >/dev/null || stop "$tool is needed"; done

if [ -z "$version" ]; then
    # The latest release's page redirects to its tag; reading that needs neither the API, its rate limit nor jq.
    latest=$(curl -fsSLI -o /dev/null -w '%{url_effective}' "$repo/releases/latest") || stop "the latest release could not be found"
    version=${latest##*/}
    from_latest=yes
fi
version=${version#v}
# Digits first, then what a tag can hold: 0.3.9, and a pre-release such as 0.4.0-rc.1.
case $version in [0-9]*) ;; *) stop "'$version' is not a release version" ;; esac
case $version in *[!0-9A-Za-z.-]*) stop "'$version' is not a release version" ;; esac

name="yas-$version-x86_64-linux"
tmp=$(mktemp -d)
# dash runs the EXIT trap only on a normal exit, so a signal is turned into one; the copy being tried goes too.
trap 'rm -rf "$tmp"; rm -f "$dir/.yas.new"' EXIT
trap 'exit 130' INT TERM HUP

say "downloading $version"
if ! curl -fsSL -o "$tmp/$name.tar.gz" "$repo/releases/download/v$version/$name.tar.gz"; then
    # A release can be published before its binary is built and attached.
    [ "$from_latest" = no ] || stop "$name.tar.gz could not be downloaded; if $version was just released its binary may still be building: try again in a few minutes, or install an older release with --version"
    stop "$name.tar.gz could not be downloaded"
fi
curl -fsSL -o "$tmp/$name.tar.gz.sha256" "$repo/releases/download/v$version/$name.tar.gz.sha256" || stop "its checksum could not be downloaded"
(cd "$tmp" && sha256sum -c --status "$name.tar.gz.sha256") || stop "the download does not match its checksum"
tar -xzf "$tmp/$name.tar.gz" -C "$tmp" || stop "the download could not be unpacked"

mkdir -p "$dir" "$share"
[ ! -d "$dir/yas" ] || stop "$dir/yas is a folder; choose another place with --dir"
# Copied beside the old binary and renamed over it once it starts here, so a running or working yas stays intact.
if ! { cp "$tmp/$name/yas" "$dir/.yas.new" && chmod 755 "$dir/.yas.new"; }; then
    rm -f "$dir/.yas.new"
    stop "yas could not be copied to $dir"
fi
if ! "$dir/.yas.new" --version >/dev/null; then
    rm -f "$dir/.yas.new"
    stop "yas $version does not start on this system, so it was not installed"
fi
mv -f "$dir/.yas.new" "$dir/yas"
rm -rf "$share/licenses"
mkdir -p "$share/licenses"
cp -R "$tmp/$name/LICENSE-MIT" "$tmp/$name/LICENSE-APACHE" "$tmp/$name/third_party" "$share/licenses/" || stop "the licenses could not be copied to $share"

say "installed $("$dir/yas" --version) in $dir"
case ":$PATH:" in
    *":$dir:"*)
        found=$(command -v yas || true)
        [ "$found" = "$dir/yas" ] || say "but $found comes first in PATH: remove it, or put $dir before it"
        exit 0 ;;
esac

if [ "$modify_path" = no ]; then
    say "$dir is not in PATH; to run yas by name, add it: export PATH=\"$dir:\$PATH\""
    exit 0
fi
# The line is written inside double quotes, where these characters would be expanded or would end it.
case $dir in
    *[\"\$\`\\]* | *"
"*) say "$dir is not in PATH, and it has characters that cannot go in a profile: add it to PATH yourself"; exit 0 ;;
esac

# $SHELL is not set in a container, under cron or in many CI runners.
case ${SHELL:-} in
    */bash | bash) profile=$HOME/.bashrc; line="export PATH=\"$dir:\$PATH\"" ;;
    */zsh | zsh) profile=${ZDOTDIR:-$HOME}/.zshrc; line="export PATH=\"$dir:\$PATH\"" ;;
    */fish | fish)
        profile=${XDG_CONFIG_HOME:-$HOME/.config}/fish/conf.d/yas.fish
        line="fish_add_path --path \"$dir\"" ;;
    *) profile=$HOME/.profile; line="export PATH=\"$dir:\$PATH\"" ;;
esac
add_line() {
    if [ -f "$1" ] && grep -qxF "$line" "$1"; then
        say "$1 already adds $dir to PATH"
    else
        mkdir -p "$(dirname "$1")"
        printf '\n# Added by the yas installer.\n%s\n' "$line" >>"$1" || stop "$1 could not be changed; add this line to it: $line"
        say "added $dir to PATH in $1"
    fi
}
add_line "$profile"
# A bash login shell reads the first of these that exists and nothing else, so ~/.bashrc alone would not reach it.
if [ "$profile" = "$HOME/.bashrc" ]; then
    for login in "$HOME/.bash_profile" "$HOME/.bash_login"; do
        [ -f "$login" ] || continue
        grep -q 'bashrc' "$login" || add_line "$login"
        break
    done
fi
say "open a new terminal, or run this to use yas in this one: $line"
