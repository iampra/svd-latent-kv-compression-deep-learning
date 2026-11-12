def unit_id(layer, kind):
    if type(layer) is not int or layer < 0 or kind not in {"k", "v"}:
        raise ValueError("Expected a nonnegative layer and kind k/v")
    return f"L{layer:02d}_{kind}"


def ranks_from_units(ranks):
    result = {}
    for unit, rank in ranks.items():
        layer, kind = unit.rsplit("_", 1)
        index = int(layer.removeprefix("L"))
        if unit != unit_id(index, kind) or type(rank) is not int or rank < 1:
            raise ValueError(f"Invalid rank entry {unit}: {rank}")
        result.setdefault(index, {})[kind] = rank
    if any(set(kv) != {"k", "v"} for kv in result.values()):
        raise ValueError("Every layer requires both K and V ranks")
    return result


def latent_bytes(ranks, tokens, batch_size=1, element_size=4):
    """Payload bytes only: B * T * element_size * sum(layer K rank + V rank)."""
    if any(type(x) is not int or x < 1 for x in (tokens, batch_size, element_size)):
        raise ValueError("tokens, batch_size and element_size must be positive integers")
    if not ranks or any(set(kv) != {"k", "v"} for kv in ranks.values()):
        raise ValueError("Every layer requires both K and V ranks")
    values = [r for kv in ranks.values() for r in kv.values()]
    if any(type(r) is not int or r < 1 for r in values):
        raise ValueError("Ranks must be positive integers")
    return batch_size * tokens * element_size * sum(values)
