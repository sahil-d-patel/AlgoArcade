"""The registry as an HTML table that sorts on a header click. Plotly's table does not sort, and
a sorting library would be a new dependency, so the script is inline and needs no network."""

from html import escape

import pyarrow as pa

SORT = """
<script>
document.querySelectorAll("table.runs th").forEach((th, column) => {
  th.addEventListener("click", () => {
    const body = th.closest("table").tBodies[0];
    const rows = Array.from(body.rows);
    const sign = th.dataset.order === "asc" ? -1 : 1;
    th.closest("tr").querySelectorAll("th").forEach((other) => delete other.dataset.order);
    th.dataset.order = sign === 1 ? "asc" : "desc";
    const key = (row) => row.cells[column].textContent;
    // Decided once per column: a hex hash such as 1234567 parses as a number, and mixing
    // numeric and text comparisons in one column would make the order arbitrary.
    const numeric = rows.every((row) => key(row) === "" || !isNaN(Number(key(row))));
    rows.sort((a, b) => {
      if (key(a) === "" || key(b) === "") return (key(a) === "") - (key(b) === "");
      const order = numeric ? Number(key(a)) - Number(key(b)) : key(a).localeCompare(key(b));
      return sign * order;
    });
    rows.forEach((row) => body.appendChild(row));
  });
});
</script>
"""

STYLE = "<style>table.runs th { cursor: pointer; }</style>"


def sortable_table(rows: pa.Table) -> str:
    head = "".join(f"<th>{escape(name)}</th>" for name in rows.column_names)
    body = "".join(
        "<tr>" + "".join(f"<td>{'' if v is None else escape(str(v))}</td>" for v in row) + "</tr>"
        for row in zip(*(column.to_pylist() for column in rows.columns), strict=True)
    )
    return (
        f'{STYLE}<table class="runs"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'
        f"{SORT}"
    )
