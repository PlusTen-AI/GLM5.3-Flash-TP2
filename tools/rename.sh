#!/bin/bash
# rename.sh <short-name> <ENV-PREFIX> <serving-name> [project] [ckpt-folder] — (once, in a fresh copy of base) replace
# base's placeholders everywhere in the tree (git-tracked or not; .git, .venv, ref/, results/, .work/ left out):
#   xx               → <short-name>   image <short>-plus, containers <short>-tp2-plus[-dev], C++ namespace, CMake
#                                     target, metric prefix <short>_, torch extension names, temp files
#   XX_              → <ENV-PREFIX>_  environment variables (XX_PATCHES, XX_SERVER_API_KEY, …), the XX_PATCH macro
#   xx-proj          → [project]      container / image label project=…, the nodes' work folder (default <short-name>)
#   XX-ORG/XX-MODEL  → <serving-name> the official HF name served in the API
#   XX-CKPT          → [ckpt-folder]  the checkpoint folder name (default: the serving name's part after the /)
# <short-name>: lowercase letters / digits, starting with a letter (it is also a C++ namespace). <ENV-PREFIX>: upper case
# letters / digits, starting with a letter (no trailing _). The <…> fields of the docs (README, AGENTS, NOTICE,
# CHANGELOG, docs/design.md) are filled by hand; `MODEL:` comments in the code mark what the model adds.
# Mac bash 3.2 and Linux bash; perl does the replacing (both have it). Prints the files changed and checks that no
# placeholder is left.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 3 ] && [ $# -le 5 ] || { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
short=$1 env=$2 serve=$3 proj=${4:-$1}
ckpt=${5:-${serve##*/}}
[[ $short =~ ^[a-z][a-z0-9]*$ ]] || { echo "short-name: lowercase letters / digits, a letter first: '$short'" >&2; exit 2; }
[[ $env =~ ^[A-Z][A-Z0-9]*$ ]] || { echo "ENV-PREFIX: upper case letters / digits, a letter first: '$env'" >&2; exit 2; }
[[ $proj =~ ^[a-z0-9][a-z0-9.-]*$ ]] || { echo "project: lowercase letters, digits, . and -: '$proj'" >&2; exit 2; }
[[ $serve =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] || { echo "serving-name: <org>/<model>: '$serve'" >&2; exit 2; }
[[ $ckpt =~ ^[A-Za-z0-9._-]+$ ]] || { echo "ckpt-folder: one folder name: '$ckpt'" >&2; exit 2; }
# the placeholders as perl patterns: never part of a longer word (letters / digits on either side)
PAT='(?<![A-Za-z0-9])(?:(?:XX-ORG/XX-MODEL|XX-CKPT|xx-proj|xx)(?![A-Za-z0-9])|XX_)'
files=$(find . \( -name .git -o -name .venv -o -name __pycache__ -o -path ./ref -o -path ./results -o -path ./.work \) -prune \
  -o -type f ! -name rename.sh -print | LC_ALL=C sort)
n=0
for f in $files; do
  grep -Iq . "$f" 2>/dev/null || continue  # text files only
  perl -ne "exit 1 if m{$PAT}" "$f" && continue
  S="$serve" C="$ckpt" P="$proj" E="$env" N="$short" perl -pi -e '
    s{(?<![A-Za-z0-9])XX-ORG/XX-MODEL(?![A-Za-z0-9])}{$ENV{S}}g;
    s{(?<![A-Za-z0-9])XX-CKPT(?![A-Za-z0-9])}{$ENV{C}}g;
    s{(?<![A-Za-z0-9])xx-proj(?![A-Za-z0-9])}{$ENV{P}}g;
    s{(?<![A-Za-z0-9])XX_}{$ENV{E}_}g;
    s{(?<![A-Za-z0-9])xx(?![A-Za-z0-9])}{$ENV{N}}g;' "$f"
  echo "  $f"
  n=$((n + 1))
done
left=$(for f in $files; do grep -Iq . "$f" 2>/dev/null && perl -ne "print \"\$ARGV:\$.: \$_\" if m{$PAT}" "$f"; done || true)
[ -z "$left" ] || { echo "$left" >&2; echo "placeholders left (above)" >&2; exit 1; }
echo "[rename] $n files · xx → $short · XX_ → ${env}_ · xx-proj → $proj · XX-ORG/XX-MODEL → $serve · XX-CKPT → $ckpt"
echo "[rename] next: fill the <…> fields of README.md, AGENTS.md, NOTICE, CHANGELOG.md, docs/design.md; grep MODEL: for the code hooks"
