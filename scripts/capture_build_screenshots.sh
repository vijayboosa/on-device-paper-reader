#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: $0 <build-id> <shot-name> [device-serial]" >&2
  echo "Example: $0 build-03-unified-reader 01-library" >&2
  exit 1
fi

BUILD_ID="$1"
SHOT_NAME="${2%.png}"
DEVICE_SERIAL="${3:-${ANDROID_SERIAL:-}}"

# Auto-detect adb binary
ADB_BIN=""
if command -v adb >/dev/null 2>&1; then
  ADB_BIN="$(command -v adb)"
elif [[ -n "${ANDROID_HOME:-}" && -x "${ANDROID_HOME}/platform-tools/adb" ]]; then
  ADB_BIN="${ANDROID_HOME}/platform-tools/adb"
elif [[ -x "${HOME}/Library/Android/sdk/platform-tools/adb" ]]; then
  ADB_BIN="${HOME}/Library/Android/sdk/platform-tools/adb"
else
  echo "Error: adb not found in PATH, \$ANDROID_HOME, or \$HOME/Library/Android/sdk/platform-tools/adb" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -d "${REPO_ROOT}/reports" ]]; then
  SCREENSHOT_BASE="reports/screenshots"
else
  SCREENSHOT_BASE="docs/screenshots"
fi

OUT_DIR="${REPO_ROOT}/${SCREENSHOT_BASE}/${BUILD_ID}"
mkdir -p "${OUT_DIR}"
OUT_FILE="${OUT_DIR}/${SHOT_NAME}.png"

ADB_ARGS=()
if [[ -n "${DEVICE_SERIAL}" ]]; then
  ADB_ARGS=(-s "${DEVICE_SERIAL}")
fi

# Capture lossless PNG directly over adb
if [[ -n "${DEVICE_SERIAL}" ]]; then
  "${ADB_BIN}" -s "${DEVICE_SERIAL}" exec-out screencap -p > "${OUT_FILE}"
else
  "${ADB_BIN}" exec-out screencap -p > "${OUT_FILE}"
fi

# Verify non-empty valid PNG magic header (\x89PNG\r\n\x1a\n)
if [[ ! -s "${OUT_FILE}" ]]; then
  echo "Error: captured file is empty: ${OUT_FILE}" >&2
  rm -f "${OUT_FILE}"
  exit 1
fi

MAGIC_HEX="$(od -An -tx1 -N4 "${OUT_FILE}" | tr -d ' \n')"
if [[ "${MAGIC_HEX}" != "89504e47" ]]; then
  echo "Error: captured file does not have a valid PNG header (got ${MAGIC_HEX}): ${OUT_FILE}" >&2
  rm -f "${OUT_FILE}"
  exit 1
fi

FILE_BYTES="$(wc -c < "${OUT_FILE}" | tr -d ' ')"
DIMS=""
if command -v sips >/dev/null 2>&1; then
  W="$(sips -g pixelWidth "${OUT_FILE}" 2>/dev/null | awk '/pixelWidth/{print $2}')"
  H="$(sips -g pixelHeight "${OUT_FILE}" 2>/dev/null | awk '/pixelHeight/{print $2}')"
  if [[ -n "${W}" && -n "${H}" ]]; then
    DIMS="${W}x${H}"
  fi
fi

echo "Captured: ${OUT_FILE}"
if [[ -n "${DIMS}" ]]; then
  echo "Size: ${FILE_BYTES} bytes (${DIMS})"
else
  echo "Size: ${FILE_BYTES} bytes"
fi
echo "Markdown snippet for BUILD_PROGRESS.md:"
echo "  <img src=\"screenshots/${BUILD_ID}/${SHOT_NAME}.png\" width=\"220\" alt=\"${SHOT_NAME}\" />"
