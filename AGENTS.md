# Repository guidance

- Build and modify all MuJoCo simulations and scene-building helpers
  programmatically with `mujoco.MjSpec`, `add_*`, and `make_flex` APIs. Do not construct
  or mutate MJCF using `xml.etree`, XML strings, or XML templates. Load existing
  external MJCF assets with `MjSpec.from_file` when appropriate.
- Keep simulations easy to understand: explain their purpose, controls, and
  important modeling assumptions, and make visual distinctions and labels clear.
