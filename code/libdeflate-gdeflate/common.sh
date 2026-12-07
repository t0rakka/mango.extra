# Sourced by the other scripts.
set -e

HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-$HERE/work}
MANGO=${MANGO:-$(cd "$HERE/../../../mango" 2>/dev/null && pwd)}
CC=${CC:-cc}

UPSTREAM_URL=https://github.com/ebiggers/libdeflate.git
NVIDIA_URL=https://github.com/NVIDIA/libdeflate.git
NVIDIA_COMMIT=8ba9502fb30d2bf728592d121f0d402e40c8cb05

BASE=$(cat "$HERE/patches/BASE")
PATCH=$HERE/patches/gdeflate.patch

UPSTREAM=$WORK/upstream
NVIDIA=$WORK/nvidia
PORT=$WORK/port
