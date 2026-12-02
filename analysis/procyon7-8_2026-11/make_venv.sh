#!/usr/bin/env bash
# Usage: make_venv.sh COMMIT OLD_VENV [REPO_URL]
#
# Make a pinned klip-tpe for a run: clone klip-tpe at COMMIT into $HOME/klip-tpe-COMMIT, make the
# virtual environment $HOME/venvs/klip-tpe-COMMIT with the Python and the packages of OLD_VENV (its
# pip freeze, klip-tpe left out), and install klip-tpe from the clone without dependencies, as the
# venvs of the earlier commits were made.  Nothing that exists is changed: the script stops if the
# clone, the venv or the package list is already there.  If a step fails after the clone, move what it
# made aside before running it again.
#
# Arguments
#   COMMIT    klip-tpe commit, 7 to 40 hex digits, such as 683f0eb
#   OLD_VENV  a venv whose packages to copy, such as $HOME/venvs/klip-tpe-5ac7396
#   REPO_URL  where to clone from (default https://github.com/astrowagner/klip-tpe)
#
# Returns
#   $HOME/klip-tpe-COMMIT          the clone, checked out at COMMIT (detached)
#   $HOME/venvs/klip-tpe-COMMIT    the venv, with klip-tpe installed from the clone
#   $HOME/venvs/klip-tpe-COMMIT.requirements.txt   OLD_VENV's pip freeze without klip-tpe
#   stdout   the clone's commit line, the venv's Python and where klip_tpe imports from
#   exit status 0 on success, 1 when a target exists, 2 for bad arguments
set -euo pipefail

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    sed -n '2,21p' "$0" >&2
    exit 2
fi
COMMIT=$1
OLD_VENV=$2
REPO_URL=${3:-https://github.com/astrowagner/klip-tpe}

if ! [[ "${COMMIT}" =~ ^[0-9a-f]{7,40}$ ]]; then
    echo "COMMIT must be 7 to 40 hex digits, not '${COMMIT}'" >&2
    exit 2
fi
[ -x "${OLD_VENV:?}/bin/pip" ] && [ -x "${OLD_VENV:?}/bin/python" ] || {
    echo "${OLD_VENV} has no bin/pip and bin/python: is it a venv?" >&2; exit 2; }

CLONE="${HOME:?}/klip-tpe-${COMMIT:?}"
VENV="${HOME:?}/venvs/klip-tpe-${COMMIT:?}"
REQ="${HOME:?}/venvs/klip-tpe-${COMMIT:?}.requirements.txt"
for p in "${CLONE:?}" "${VENV:?}" "${REQ:?}"; do
    if [ -e "${p:?}" ]; then
        echo "${p} exists; nothing changed" >&2
        exit 1
    fi
done

git clone --quiet "${REPO_URL:?}" "${CLONE:?}"
git -C "${CLONE:?}" cat-file -e "${COMMIT:?}^{commit}" 2>/dev/null || {
    echo "${COMMIT} is not in ${REPO_URL}'s branches; move ${CLONE} aside before running again" >&2; exit 2; }
git -C "${CLONE:?}" checkout --quiet --detach "${COMMIT:?}"
git -C "${CLONE:?}" log -1 --format='klip-tpe %h %s'

"${OLD_VENV:?}/bin/pip" freeze --exclude klip-tpe > "${REQ:?}"
"${OLD_VENV:?}/bin/python" -m venv "${VENV:?}"
"${VENV:?}/bin/pip" install --quiet -r "${REQ:?}"
"${VENV:?}/bin/pip" install --quiet --no-deps "${CLONE:?}"

"${VENV:?}/bin/python" -c 'import sys; print("python", sys.version.split()[0])'
"${VENV:?}/bin/python" -c 'import klip_tpe, os; print("klip_tpe from", os.path.dirname(klip_tpe.__file__))'
echo "KT=${VENV:?}/bin/klip-tpe"
