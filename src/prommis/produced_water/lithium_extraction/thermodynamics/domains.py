"""Record Engine domain violations with their source and physical limits."""


def domain_receipts(violations):
    """Convert typed violations to JSON records and accept historical dictionaries."""
    fields = (
        "packet",
        "domain_id",
        "variable",
        "value",
        "bound",
        "side",
        "unit",
        "solute",
        "row",
        "phase",
    )
    return [
        v if isinstance(v, dict) else {field: getattr(v, field) for field in fields}
        for v in violations
    ]
