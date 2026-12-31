#!/bin/sh
# Installs or updates yas from its latest GitHub release, without root rights.
#
#   curl -fsSL https://raw.githubusercontent.com/Licenser/yas/main/install.sh | sh
#
# Run it again to update; models and settings are not touched. The binary goes to $YAS_INSTALL_DIR, by default
# ~/.local/bin, and the licenses that ship with it to ${XDG_DATA_HOME:-~/.local/share}/yas. YAS_VERSION=0.3.9 installs
# that release instead of the latest. The download is checked against the .sha256 the release workflow publishes.
#
# Exit codes: 0 installed, 1 a download, check or copy failed, 2 no release is built for this OS or processor.
set -eu

repo=https://github.com/Licenser/yas
dir=${YAS_INSTALL_DIR:-$HOME/.local/bin}
share=${XDG_DATA_HOME:-$HOME/.local/share}/yas

say() { printf 'yas: %s\n' "$*"; }
stop() { say "$1" >&2; exit "${2:-1}"; }

[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || stop "releases are built for x86_64 Linux only; see $repo#build-it-yourself" 2
for tool in curl tar sha256sum; do command -v "$tool" >/dev/null || stop "$tool is needed"; done

version=${YAS_VERSION:-}
if [ -z "$version" ]; then
    # The latest release's page redirects to its tag; reading that needs neither the API, its rate limit nor jq.
    latest=$(curl -fsSLI -o /dev/null -w '%{url_effective}' "$repo/releases/latest") || stop "the latest release could not be found"
    version=${latest##*/}
fi
version=${version#v}
case $version in '' | *[!0-9.]*) stop "'$version' is not a release version" ;; esac

name="yas-$version-x86_64-linux"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

say "downloading $version"
curl -fsSL -o "$tmp/$name.tar.gz" "$repo/releases/download/v$version/$name.tar.gz" || stop "$name.tar.gz could not be downloaded"
curl -fsSL -o "$tmp/$name.tar.gz.sha256" "$repo/releases/download/v$version/$name.tar.gz.sha256" || stop "its checksum could not be downloaded"
(cd "$tmp" && sha256sum -c --status "$name.tar.gz.sha256") || stop "the download does not match its checksum"
tar -xzf "$tmp/$name.tar.gz" -C "$tmp" || stop "the download could not be unpacked"

mkdir -p "$dir" "$share"
# Copied beside the old binary and then renamed over it, so a yas that is running keeps its file and is not left half
# written.
if ! { cp "$tmp/$name/yas" "$dir/.yas.new" && chmod 755 "$dir/.yas.new" && mv -f "$dir/.yas.new" "$dir/yas"; }; then
    rm -f "$dir/.yas.new"
    stop "yas could not be copied to $dir"
fi
rm -rf "$share/licenses"
mkdir -p "$share/licenses"
cp -R "$tmp/$name/LICENSE-MIT" "$tmp/$name/LICENSE-APACHE" "$tmp/$name/third_party" "$share/licenses/" || stop "the licenses could not be copied to $share"

say "installed $("$dir/yas" --version) in $dir"
case ":$PATH:" in
    *":$dir:"*)
        found=$(command -v yas || true)
        [ "$found" = "$dir/yas" ] || say "but $found comes first in PATH: remove it, or put $dir before it" ;;
    *) say "$dir is not in PATH; add this line to your shell's profile: export PATH=\"$dir:\$PATH\"" ;;
esac
