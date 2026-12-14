from backend.core.security.Policy import SecurityPolicy
from backend.core.security.Sandbox import WorkspaceSandbox
from backend.core.tools.ToolManager import ToolManager
from backend.core.tools.ToolRegistry import ToolRegistry


def test_tool_registry_uses_aerin_package_namespace():
    assert ToolRegistry.PACKAGE_ROOT == "backend.core.tools.builtin"


def test_default_policy_does_not_expose_agent_delegation():
    allowed = SecurityPolicy.from_config({}).allowed_tools
    assert "subagent" not in allowed
    assert "explore" not in allowed


def test_tool_manager_workspace_lifecycle_does_not_require_subagents(tmp_path):
    manager = ToolManager()
    # Avoid loading optional built-in integrations; this test targets lifecycle wiring.
    manager.get_tool = lambda _name: None
    manager.set_workspace(str(tmp_path))
    assert manager.security.sandbox.root == tmp_path.resolve()
    manager.close()


def test_structured_patch_policy_does_not_import_daena_modules(tmp_path):
    policy = SecurityPolicy.from_config({})
    sandbox = WorkspaceSandbox(tmp_path)

    allowed = policy._check_apply_patch(
        {"edits": [{"path": "notes.txt"}]},
        sandbox,
    )
    denied = policy._check_apply_patch(
        {"edits": [{"path": "../outside.txt"}]},
        sandbox,
    )

    assert allowed.allowed
    assert not denied.allowed
