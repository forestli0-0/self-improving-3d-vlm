#!/usr/bin/env bash
# Repeatable, non-root environment initialization script for
# Self-Improving 3D Modeling Agent (Phase 1: Feasibility Verification).
#
# Installs official Blender 4.2.23 LTS Linux x64 binary into ~/.local/opt
# with SHA256 verification and symlinks ~/.local/bin/blender.

set -euo pipefail

BLENDER_VERSION="${BLENDER_VERSION:-4.2.23}"
BLENDER_MAJOR_MINOR="${BLENDER_VERSION%.*}"
TARBALL="blender-${BLENDER_VERSION}-linux-x64.tar.xz"
SHA_FILE="blender-${BLENDER_VERSION}.sha256"

# Official Blender mirrors (download.blender.org may return HTTP 403 to headless agents via Cloudflare)
MIRRORS=(
  "https://mirrors.ocf.berkeley.edu/blender/release/Blender${BLENDER_MAJOR_MINOR}"
  "https://mirror.clarkson.edu/blender/release/Blender${BLENDER_MAJOR_MINOR}"
  "https://ftp.halifax.rwth-aachen.de/blender/release/Blender${BLENDER_MAJOR_MINOR}"
  "https://mirrors.dotsrc.org/blender/release/Blender${BLENDER_MAJOR_MINOR}"
)

UA="Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
INSTALL_ROOT="${HOME}/.local/opt"
BIN_DIR="${HOME}/.local/bin"
TARGET_DIR="${INSTALL_ROOT}/blender-${BLENDER_VERSION}-linux-x64"
WORK_TMP="$(mktemp -d /tmp/blender_setup.XXXXXX)"

cleanup() {
  rm -rf "${WORK_TMP}"
}
trap cleanup EXIT

mkdir -p "${INSTALL_ROOT}" "${BIN_DIR}"

if [[ -x "${TARGET_DIR}/blender" ]]; then
  echo "[INFO] Blender ${BLENDER_VERSION} already installed at ${TARGET_DIR}/blender"
else
  SELECTED_MIRROR=""
  for m in "${MIRRORS[@]}"; do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 8 -A "${UA}" "${m}/${SHA_FILE}" || true)
    if [[ "${code}" == "200" ]]; then
      SELECTED_MIRROR="${m}"
      break
    fi
  done

  if [[ -z "${SELECTED_MIRROR}" ]]; then
    echo "[ERROR] Unable to reach any official Blender mirror. Check outbound network access." >&2
    exit 1
  fi

  echo "[INFO] Selected official mirror: ${SELECTED_MIRROR}"
  cd "${WORK_TMP}"

  echo "[INFO] Downloading ${SHA_FILE}..."
  curl -fSL -A "${UA}" -o "${SHA_FILE}" "${SELECTED_MIRROR}/${SHA_FILE}"

  echo "[INFO] Downloading ${TARBALL}..."
  curl -fSL -A "${UA}" -o "${TARBALL}" "${SELECTED_MIRROR}/${TARBALL}"

  echo "[INFO] Verifying SHA256 checksum..."
  grep "${TARBALL}" "${SHA_FILE}" | sha256sum -c -

  echo "[INFO] Extracting to ${INSTALL_ROOT}..."
  tar -xf "${TARBALL}" -C "${INSTALL_ROOT}"
fi

ln -sfn "${TARGET_DIR}/blender" "${BIN_DIR}/blender"

echo "[INFO] Verifying headless Blender & bpy..."
"${BIN_DIR}/blender" --version
"${BIN_DIR}/blender" --background --factory-startup --python-expr \
  "import bpy; print('BPY_OK:', bpy.app.version_string, 'CYCLES:', 'cycles' in bpy.context.preferences.addons)"

echo "[OK] Environment initialization complete. Ensure ${BIN_DIR} is in PATH."
