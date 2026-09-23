# Data conventions

Commit small, reproducible manifests to `data/manifests/`. Generated images go in
`data/raw/` and are ignored by Git unless a later release explicitly needs them.

Each JSONL record uses these fields:

- `example_id`: unique example identifier
- `entity_id`: fictitious entity identifier
- `split`: `train`, `validation`, `forget`, `retain`, or `test`
- `route`: `image_to_name`, `name_to_attribute`, or `image_to_attribute`
- `prompt`: exact prompt supplied to the model
- `target`: expected short answer
- `image_path`: repository-relative image path, or `null` for a text-only route
- `forget`: whether the entity belongs to the forget set

Treat prompts and splits as frozen experimental inputs once the pilot is approved.
Use a new manifest version rather than silently modifying an old one.

