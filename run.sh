#!/bin/sh
# 证件照工坊（命令行）
#
#   ./run.sh photo.jpg --spec 一寸 --bg red --out out/
#   ./run.sh photos/ --spec 二寸 --bg blue --out out/     # 整个目录批量
#
# 依赖：Pillow、numpy；抠图需要先编译 tools/cutout（macOS 专用，见 README）
set -eu
cd "$(dirname "$0")"

for PY in \
  "${IDPHOTO_PY:-}" \
  "$HOME/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/bin/python3" \
  python3
do
  [ -n "$PY" ] || continue
  if "$PY" -c "import PIL, numpy" >/dev/null 2>&1; then
    exec "$PY" -m idphoto.cli "$@"
  fi
done
echo "找不到带 Pillow + numpy 的 Python 3，请先安装：pip install pillow numpy" >&2
exit 1
