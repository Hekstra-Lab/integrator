# Helpers sourced by the job scripts.

# row_fields I: set NAME RUN MOS EN DOMS XTAL NUMIMG EXTRA from data row I (0-based) of datasets.tsv
row_fields() {
  local row
  row=$(grep -v '^#' "$HERE/datasets.tsv" | tail -n +2 | grep -v '^[[:space:]]*$' | sed -n "$(( $1 + 1 ))p")
  [[ -n "$row" ]] || { echo "no data row $1 in datasets.tsv" >&2; exit 1; }
  IFS=$'\t' read -r NAME RUN MOS EN DOMS XTAL NUMIMG EXTRA <<<"$row"
  [[ "${EXTRA:-}" == "-" ]] && EXTRA=""
  return 0
}
