"""Keep simulation scenes on the programmatic MuJoCo specification API."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_examples_and_scene_helpers_do_not_build_mjcf():
    """External MJCF assets may be loaded with MjSpec.from_file and exported."""
    paths = sorted((ROOT / "examples").rglob("*.py"))
    paths.extend(sorted((ROOT / "src/mjsim").rglob("*.py")))
    violations = []
    for path in paths:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
                if node.module == "xml":
                    modules.extend(f"xml.{alias.name}" for alias in node.names)
            else:
                modules = []
            if any(
                name.startswith(("xml.etree", "xml.dom", "lxml")) for name in modules
            ):
                violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: XML parser")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                name = node.func.attr
                if name in {"from_xml_string", "from_xml_path"} or (
                    name == "from_string"
                    and (
                        "MjSpec" in ast.unparse(node.func.value)
                        or isinstance(node.func.value, ast.Name)
                        and node.func.value.id in {"spec", "scene"}
                    )
                ):
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: {name}")
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and "<mujoco" in node.value.lower()
            ):
                violations.append(
                    f"{path.relative_to(ROOT)}:{node.lineno}: inline MJCF"
                )
    assert not violations, "Build scenes with MjSpec instead:\n" + "\n".join(violations)
