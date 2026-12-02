#!/usr/bin/env bash
# P1C gate: build the P1C kernel sources to cubins with the repository's flags (zig/build/cuda.zig: the kernel's
# flags, then torch_flags), list every kernel's resources with cuobjdump, scan the SASS with nvdisasm for local-memory
# instructions, and fail on any stack frame or local memory. Writes the resource table.
#
#   tools/dsv41-zig/build_p1c_sm121.sh [out_dir]
#
# Environment: NVCC (default /usr/local/cuda/bin/nvcc), ARCH (default sm_121; sm_90 checks syntax and ptxas on a
# CUDA 12.0 host), CUOBJDUMP and NVDISASM (default: next to NVCC).
# Exit 0: every entry the host loads present, every kernel STACK:0 and LOCAL:0, no LDL / STL in its SASS.
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
ARCH=${ARCH:-sm_121}
bindir=$(dirname "$NVCC")
CUOBJDUMP=${CUOBJDUMP:-$bindir/cuobjdump}
NVDISASM=${NVDISASM:-$bindir/nvdisasm}
out=${1:-$root/zig-out/p1c-$ARCH}
mkdir -p "$out"

torch=(-D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__
       -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -std=c++20)
# name, source, flags (zig/build/cuda.zig's entries)
units=(
  "dsv41_x3gm|zig/kernels/cuda/dsv41/x3gm_prefill.cu|-O3"
  "dsv41_rdma|zig/kernels/cuda/dsv41/rdma_gather.cu|-O3"
)

# the entries exl3_experts.zig X3gm and rdma.zig load by name (plan and rot: X3gm.plan_sym, X3gm.rot_sym)
need=(dsv41_x3gm_gu_w4 dsv41_x3gm_dn_w4 dsv41_x3gm_gu_w6 dsv41_x3gm_dn_w6 dsv41_x3gm_gu_w58 dsv41_x3gm_dn_w58
      dsv41_x3gm_gu_w4568 dsv41_x3gm_dn_w4568 dsv41_x3gm_gu_w10 dsv41_x3gm_dn_w10 dsv41_x3gm_combine
      _ZN15dsv41_x3gm_plan11plan_kernelEPKiiiiPiS2_S2_S2_S2_
      _ZN10dsv41_x3gm10rot_kernelI13__nv_bfloat16Li2EEEvPKT_iPKiPK6__halfS9_PS7_SA_iii
      dsv41_rdma_fused dsv41_rdma_stage dsv41_rdma_collect dsv41_rdma_collect_into)

table=$out/resources.txt
: > "$table"
printf '%-24s %-64s %5s %6s %6s %7s %5s\n' unit kernel REG STACK LOCAL SHARED LDST >> "$table"
fail=0
for u in "${units[@]}"; do
  IFS='|' read -r name src flags <<< "$u"
  cubin=$out/$name.cubin
  # shellcheck disable=SC2086
  "$NVCC" -cubin -arch="$ARCH" $flags "${torch[@]}" --ptxas-options=-v -o "$cubin" "$root/$src" 2> "$out/$name.ptxas.txt"
  "$CUOBJDUMP" --dump-resource-usage "$cubin" > "$out/$name.res.txt"
  "$NVDISASM" -c "$cubin" > "$out/$name.sass"
  # cuobjdump: "Function <name>:" then "REG:n STACK:n SHARED:n LOCAL:n ..."
  while read -r fn; do
    line=$(grep -A1 -F "Function $fn:" "$out/$name.res.txt" | tail -n1)
    reg=$(sed -n 's/.*REG:\([0-9]*\).*/\1/p' <<< "$line")
    stack=$(sed -n 's/.*STACK:\([0-9]*\).*/\1/p' <<< "$line")
    local_=$(sed -n 's/.*LOCAL:\([0-9]*\).*/\1/p' <<< "$line")
    shared=$(sed -n 's/.*SHARED:\([0-9]*\).*/\1/p' <<< "$line")
    # the function's SASS between its .text label and the next one: local loads and stores
    ldst=$(awk -v f=".text.$fn:" '$0 ~ /^\.text\./ || index($0, f) == 1 { on = index($0, f) == 1 } on && /(LDL|STL)[. ]/ { n++ } END { print n + 0 }' "$out/$name.sass")
    st=ok
    if [[ "$stack" != 0 || "$local_" != 0 || "$ldst" != 0 ]]; then st=FAIL; fail=1; fi
    printf '%-24s %-64s %5s %6s %6s %7s %5s %s\n' "$name" "$fn" "$reg" "$stack" "$local_" "$shared" "$ldst" "$st" >> "$table"
  done < <(sed -n 's/^[[:space:]]*Function \([^:]*\):.*/\1/p' "$out/$name.res.txt")
done
cat "$table"
for fn in "${need[@]}"; do
  if ! awk '{print $2}' "$table" | grep -qx "$fn"; then echo "P1C gate: entry $fn missing" >&2; fail=1; fi
done
if [[ $fail != 0 ]]; then
  echo "P1C gate FAIL ($ARCH): an entry is missing, or a kernel has a stack frame or local memory" >&2
  exit 1
fi
echo "P1C gate PASS ($ARCH): every kernel STACK:0 LOCAL:0, no LDL/STL; table $table"
