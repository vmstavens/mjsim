# Repository guidance

- Build and modify MuJoCo scenes programmatically with `mujoco.MjSpec` and its
  `add_*` APIs. Do not generate or mutate MJCF with `xml.etree`, string-built
  XML, or equivalent XML templating for new simulation examples. Loading an
  existing external MJCF asset with `MjSpec.from_file` is fine when appropriate.
