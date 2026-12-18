"""Human-readable tables with axis metadata for subsequent analyses."""
from intermezzo.storage import encode, write_json, write_table


def _pass_tables(r, path, prefix):
    d = r.diagnostics
    write_table(path / (prefix + "profiles.tsv"), r.W, r.channels, r.components,
                row_named=d.row_named, col_named=False, channel_system=d.get("channel_system"))
    write_table(path / (prefix + "exposures.tsv"), r.H, r.components, r.specimens,
                row_named=False, col_named=d.col_named, positions=d.positions)


def summaries(result, path):
    if result.operation == "cohort":
        _pass_tables(result.initial, path, "initial-")
        if result.cleaned:
            _pass_tables(result.cleaned, path, "cleaned-")
    elif result.operation in ("discover", "fit"):
        _pass_tables(result, path, "")
    elif result.operation == "screen":
        write_json(path / "proposals.json", encode(result.proposed))
    else:
        raise ValueError("unknown analysis operation")
