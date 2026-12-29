# Sourced by the rehearsal and by the switch job: the one way this cell changes the kernel a pass's links follow.
#
#   set_pass_kernel FILE KERNEL
#
# A training link of the SFT-v2.2 cell reads out/pass_kernel.txt once, when it starts (cell.env, resolve_kernel), and
# trains with the kernel the file names.  The new name is written beside the file and renamed over it, so a start
# that reads at that moment finds the old name or the new one, never an empty file or half a line.
set_pass_kernel() {
  local file=$1 kernel=$2 beside
  [[ "$kernel" == stock || "$kernel" == sdpa_windowed ]] || { echo "not a kernel: $kernel" >&2; return 2; }
  [[ -d "$(dirname "$file")" ]] || { echo "no folder for $file" >&2; return 2; }
  beside=$(dirname "$file")/.pass_kernel.switch.$$.${SLURM_JOB_ID:-manual}
  echo "$kernel" > "$beside" || return 2
  mv -f "$beside" "$file" || { rm -f "$beside"; return 2; }
  [[ "$(cat "$file" 2>/dev/null)" == "$kernel" ]] || { echo "$file does not name $kernel after the write" >&2; return 2; }
}
