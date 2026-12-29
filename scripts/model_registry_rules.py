"""Shared model identity rules for code generation and QA."""

def resolve_registry(entries):
    """(models, errors): variant -> its row, and human-readable problems.

    Every variant has one row, and the variant is the model's only name.
    """
    errors = []
    models = {}
    for entry in entries:
        variant = entry.get("variant")
        if not isinstance(variant, str) or not variant:
            errors.append("NO VARIANT {}: the row has no variant".format(entry.get("model_name")))
            continue
        if entry.get("model_name") != variant:
            errors.append('OLD NAME "{}": model_name must equal the variant {}'.format(
                entry.get("model_name"), variant))
        if entry.get("alias_of") is not None:
            errors.append("ALIAS {}: alias_of must be null".format(variant))
        for key in ("add_model_task", "task_legacy"):
            if key in entry:
                errors.append('LEGACY TASK {}: drop "{}"; the task directory "task" is a '
                              "model's only task name".format(variant, key))
        if variant in models:
            errors.append("DUPLICATE VARIANT {}".format(variant))
            continue
        models[variant] = entry
    return models, errors
