# Forms

One JSON file per task (`tasks/`) and per workflow (`workflows/`). Each describes the
entry point it launches (`task_name` / `workflow_name`) and every input:
- type, default, minimum and maximum, and allowed values;
- a title and help text, grouped into sections;
- which inputs show only when another has a given value (for example the Materials Project
  ID only when the source is "mp_id").

The platform's front end renders these as web forms and passes the values straight to the
Flyte entry point. Outside the platform they are a full reference for each input: read them
before writing `pyflyte run` arguments.
