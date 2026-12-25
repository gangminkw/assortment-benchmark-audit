#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM_DIR="${ROOT_DIR}/upstream"

if [ -d "${UPSTREAM_DIR}/.git" ]; then
    echo "upstream/ already exists at ${UPSTREAM_DIR}"
    exit 0
fi

git clone https://github.com/wch444/Assortment-Benchmark.git "${UPSTREAM_DIR}"
echo "Cloned wch444/Assortment-Benchmark into ${UPSTREAM_DIR}"
