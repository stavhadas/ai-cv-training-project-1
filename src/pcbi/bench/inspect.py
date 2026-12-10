def shape_hooks(model, module_names) -> tuple[list, list]:
    """
    registers a forward hook on each named module, each record is (module_name, output_shape). Handles tuple outputs

    Returns:
        records: list of (module_name, output_shape)
        handles: list of hook handles
    """
    records = []
    handles = []

    def make_hook(name):
        def hook(module, inputs, output):
            out = output[0] if isinstance(output, tuple) else output
            records.append((name, tuple(out.shape)))

        return hook

    found = set()
    for name, module in model.named_modules():
        if name in module_names:
            handles.append(module.register_forward_hook(make_hook(name)))
            found.add(name)

    missing = [name for name in module_names if name not in found]
    if missing:
        remove_hooks(handles)
        raise ValueError(f"no module named {', '.join(missing)} in {type(model).__name__}")

    return records, handles

def remove_hooks(handles):
    """
    removes all hooks in handles
    """
    for handle in handles:
        handle.remove()
