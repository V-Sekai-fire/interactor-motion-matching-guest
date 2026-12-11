#!/bin/sh
# Build a RISC-V sandbox guest at one precision, in the RISC-V toolchain.
#   build-guest.sh <workdir> <guest-src-dir> <elf-name> <single|double>
# <guest-src-dir> holds the CMakeLists that calls add_stage_elf. <elf-name> is
# the add_stage_elf target (e.g. mm). <workdir> must contain 5-repository/
# and 2-contract/ (the manifest's sibling checkouts).
set -e
WORK=$1; SRC=$2; NAME=$3; PREC=$4
SYSROOT="$WORK/5-repository/riscv64-sysroot"
RUNTIME="$WORK/2-contract/guest-runtime"
[ -f "$SYSROOT/toolchain.cmake" ] || { echo "no $SYSROOT/toolchain.cmake"; exit 1; }
[ -d "$RUNTIME" ] || { echo "no $RUNTIME"; exit 1; }
case $PREC in
  double) D=-DDOUBLE_PRECISION=ON; WANT=40 ;;
  single) D=-DDOUBLE_PRECISION=OFF; WANT=24 ;;
  *) echo "precision: single|double"; exit 1 ;;
esac
OUT="$WORK/build/$NAME.$PREC"
rm -rf "$OUT"
cmake -S "$SRC" -B "$OUT/rv64" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$SYSROOT/toolchain.cmake" \
  -DGUEST_RUNTIME_ROOT="$RUNTIME" \
  -DGUEST_ELF_DIR="$OUT" $D
ninja -C "$OUT/rv64" "$NAME"
# the .sandbox_variant Variant size, asserted by the precision we just built
python3 tools/check-variant.py "$OUT/$NAME.elf" "$WANT"
echo "built $OUT/$NAME.elf ($WANT-byte Variant)"
