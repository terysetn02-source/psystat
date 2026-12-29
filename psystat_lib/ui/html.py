"""Building blocks for result pages."""


def note(text):
    return f"<div class='interpret'><i>Note.</i> {text}</div>"


def box(text):
    return (f"<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; margin:10px 0; "
            f"font-size:13px; color:#1B5E3B;'>{text}</div>")


def warn(text):
    return (f"<div style='background:#FEF3C7; border-left:4px solid #D97706; padding:10px 14px; margin:12px 0; "
            f"font-size:13px; color:#78350F;'>{text}</div>")


def table(head, rows):
    """head: column titles; rows: lists of cells, the first one left-aligned."""
    out = "<table class='apa'><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
    for row in rows:
        out += f"<tr><td style='text-align:left;'>{row[0]}</td>" + "".join(f"<td>{c}</td>" for c in row[1:]) + "</tr>"
    return out + "</table>"
