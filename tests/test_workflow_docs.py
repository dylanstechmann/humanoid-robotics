"""Acceptance tests for workflow documentation and repo-local rules (R1).

Strictly stdlib-only so ``PYTHONPATH=src python3 -B -m unittest discover -s tests``
runs with zero third-party dependencies.
"""

from __future__ import annotations

from pathlib import Path
import re
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
AGENTS_MD = REPO_ROOT / "AGENTS.md"
PLAYBOOK_MD = REPO_ROOT / "docs" / "antigravity-workflow-playbook.md"
README_MD = REPO_ROOT / "README.md"
GITIGNORE_PATH = REPO_ROOT / ".gitignore"

FORBIDDEN_PATH_RE = re.compile(
    "|".join(
        (
            "/work" + "space/",
            "/ho" + "me/",
            "/Us" + "ers/",
            r"[A-Za-z]:\\",
        )
    )
)

REPO_TOP_PREFIXES = (
    "src/",
    "interfaces/",
    "docs/",
    "robots/",
    "tools/",
    "rl/",
    "benchmarks/",
    "experiments/",
    ".github/",
    "examples/",
    "tests/",
    "LICENSES/",
)
ROOT_FILENAMES = frozenset(
    {
        "AGENTS.md",
        "README.md",
        "pyproject.toml",
        ".gitignore",
        "NOTICE",
    }
)
BUILTIN_SLASH_COMMANDS = (
    "/plan",
    "/grill-me",
    "/boost",
    "/teamwork",
    "/goal",
    "/compact",
    "/learn",
    "/browser",
    "/schedule",
)
CITED_CORE_SKILLS = (
    "review-team",
    "blender-creation",
    "mujoco-python",
    "mujoco-audit",
    "mujoco-studio-sidecar",
    "mujoco-showcase-shot",
    "mujoco-studio",
    "mujoco-gui",
    "mujoco-spec-editing",
    "mujoco-rendering",
    "mujoco-accelerated",
    "mujoco-parity",
    "mujoco-playground-rl",
)


def _discover_installed_skills() -> set[str]:
    """Return installed skill names from local agent/plugin directories, if any."""
    home = Path.home()
    roots = (
        home / ".agents" / "skills",
        home / ".gemini" / "config" / "plugins",
    )
    found: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for skill_md in root.rglob("SKILL.md"):
            found.add(skill_md.parent.name)
            text = skill_md.read_text(encoding="utf-8", errors="replace")
            fm = re.match(r"^---\s*\n(.*?)\n---", text, flags=re.DOTALL)
            if fm:
                name_match = re.search(
                    r"^name[:]\s*(.+)$", fm.group(1), flags=re.MULTILINE
                )
                if name_match:
                    found.add(name_match.group(1).strip().strip("\"'"))
    return found


def _extract_repo_path_candidates(markdown_text: str) -> set[str]:
    """Extract repo-relative file, directory, and glob references from markdown."""
    candidates: set[str] = set()

    # Markdown link targets.
    for target in re.findall(r"\]\(([^)]+)\)", markdown_text):
        cleaned = target.strip().split("#", 1)[0]
        if cleaned and not cleaned.startswith(("http://", "https://")):
            candidates.add(cleaned)

    # Inline code spans (outside fenced blocks) and command tokens (inside fences).
    fences = re.findall(r"```[^\n]*\n(.*?)```", markdown_text, flags=re.DOTALL)
    no_fences = re.sub(r"```[^\n]*\n.*?```", "\n", markdown_text, flags=re.DOTALL)
    inline_spans = re.findall(r"`([^`]+)`", no_fences)

    raw_tokens: list[str] = []
    for span in inline_spans:
        raw_tokens.extend(span.split())
    for block in fences:
        for line in block.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            raw_tokens.extend(stripped.split())

    for tok in raw_tokens:
        cleaned = tok.strip("`'\",;():[]")
        if cleaned.startswith("--") and "=" in cleaned:
            cleaned = cleaned.split("=", 1)[1].strip("`'\",;():[]")
        if not cleaned or "<" in cleaned or ">" in cleaned:
            continue
        if cleaned.startswith(("http://", "https://", "-")):
            continue
        if cleaned.startswith(".\\"):
            cleaned = cleaned[2:].replace("\\", "/")
        if cleaned in ROOT_FILENAMES or cleaned == "../AGENTS.md":
            candidates.add(cleaned)
            continue
        if cleaned.startswith(REPO_TOP_PREFIXES):
            candidates.add(cleaned)

    return candidates


class WorkflowDocsTests(unittest.TestCase):
    def test_required_workflow_files_and_readme_links_exist(self) -> None:
        for path in (AGENTS_MD, PLAYBOOK_MD, README_MD, GITIGNORE_PATH):
            self.assertTrue(path.is_file(), f"Missing required file: {path}")

        readme_text = README_MD.read_text(encoding="utf-8")
        playbook_text = PLAYBOOK_MD.read_text(encoding="utf-8")

        self.assertIn(
            "(docs/antigravity-workflow-playbook.md)",
            readme_text,
            "README.md must link to docs/antigravity-workflow-playbook.md",
        )
        self.assertIn("(docs/architecture.md)", readme_text)
        self.assertIn("(docs/roadmap.md)", readme_text)
        self.assertIn("AGENTS.md", playbook_text)

        # Preserve existing documented counts and smoke policy label in README.md.
        for token in ("fifteen", "55/55", "smoke_untrained"):
            self.assertIn(token, readme_text)

    def test_gitignore_lists_mujoco_log(self) -> None:
        lines = [
            line.strip()
            for line in GITIGNORE_PATH.read_text(encoding="utf-8").splitlines()
        ]
        self.assertIn("MUJOCO_LOG.TXT", lines)

    def test_pure_ascii_and_zero_host_paths(self) -> None:
        for path in (
            AGENTS_MD,
            PLAYBOOK_MD,
            GITIGNORE_PATH,
            Path(__file__).resolve(),
        ):
            raw = path.read_text(encoding="utf-8")
            self.assertTrue(raw.isascii(), f"Non-ASCII character found in {path.name}")
            match = FORBIDDEN_PATH_RE.search(raw)
            self.assertIsNone(
                match, f"Forbidden host-specific path in {path.name}: {match}"
            )

        readme_raw = README_MD.read_text(encoding="utf-8")
        self.assertIsNone(
            FORBIDDEN_PATH_RE.search(readme_raw),
            "Forbidden host-specific path in README.md",
        )
        # Verify the M1-modified bottom footer paragraph in README.md is pure ASCII.
        footer_idx = readme_raw.rfind("See [architecture and ownership]")
        self.assertGreater(footer_idx, 0)
        self.assertTrue(
            readme_raw[footer_idx:].isascii(),
            "Non-ASCII character found in README.md footer paragraph",
        )

    def test_agents_md_documents_safety_honesty_and_core_invariants(self) -> None:
        agents_text = AGENTS_MD.read_text(encoding="utf-8")
        required_tokens = (
            "hobby",
            "learning",
            "AI-assisted",
            "simulation_only: true",
            "physical_operation_authorized: false",
            "manufacturing_release: false",
            "BG-001..015",
            "UNRESOLVED",
            "quality",
            '"quality": "smoke_untrained"',
            '"smoke_short_run"',
            "-ExportOut rl/runs/",
            "src/humanoid_robotics/",
            "dependencies = []",
            "rl/export_policy.py",
            "OBS_DIM=1515",
            "ACTION_DIM=416",
            "OBS_LAYOUT",
            "mujoco==4.1.0",
            "uv run --no-project",
            "MUJOCO_GL=osmesa",
            "tools/anthro/build_anthro_model.py",
            "check",
            "interfaces/portfolio-links.json",
            "interfaces/wave2-portfolio-links.json",
            "interfaces/wave4-portfolio-links.json",
            "audit-anthro-specs",
            "audit-settlement-run",
            "audit-subsystem-evidence",
            ".github/workflows/ci.yml",
            "benchmarks/run_all.py",
            "PYTHONPATH=src python3 -B -m unittest discover -s tests",
        )
        for token in required_tokens:
            self.assertIn(
                token,
                agents_text,
                f"AGENTS.md missing required invariant token: {token}",
            )

    def test_referenced_repo_paths_exist_on_disk(self) -> None:
        verified: set[str] = set()
        for doc_path in (AGENTS_MD, PLAYBOOK_MD):
            text = doc_path.read_text(encoding="utf-8")
            self.assertNotIn(
                "antigravity_slash_workflow_plan.md",
                text,
                f"{doc_path.name} must not cite internal scratch artifacts",
            )
            candidates = _extract_repo_path_candidates(text)
            for rel in sorted(candidates):
                if rel == "../AGENTS.md":
                    if (REPO_ROOT.parent / "AGENTS.md").exists():
                        self.assertTrue((REPO_ROOT.parent / "AGENTS.md").is_file())
                    continue
                if rel == "examples/**":
                    examples_dir = REPO_ROOT / "examples"
                    self.assertTrue(examples_dir.is_dir(), f"{doc_path.name}: {rel}")
                    self.assertTrue(any(examples_dir.rglob("*")), rel)
                    verified.add(rel)
                    continue
                if "*" in rel:
                    matches = list(REPO_ROOT.glob(rel))
                    self.assertTrue(
                        matches,
                        f"{doc_path.name} glob matched nothing on disk: {rel}",
                    )
                    verified.add(rel)
                    continue
                target = REPO_ROOT / rel
                self.assertTrue(
                    target.exists(),
                    f"{doc_path.name} references non-existent repo path: {rel}",
                )
                verified.add(rel)

        # Ensure key paths and M2-M4 cross-links were genuinely parsed and checked.
        for expected in (
            "AGENTS.md",
            "README.md",
            "pyproject.toml",
            "docs/antigravity-workflow-playbook.md",
            "docs/anthro-01-model-audit.md",
            "tools/anthro/build_anthro_model.py",
            "tools/anthro/build_anthro_workbench_asset.py",
            "tools/anthro/compose_anthro_scene.py",
            "tools/anthro/render_anthro_visuals.py",
            "tools/anthro/studio/README.md",
            "rl/batch_rollout.py",
            "rl/parity_mjwarp.py",
            "robots/anthro-01/model/anthro01_physics.xml",
            "robots/anthro-01/policies/smoke_untrained.json",
            "rl/train_rtx3080.ps1",
        ):
            self.assertIn(expected, verified)

    def test_playbook_distinguishes_builtin_commands_and_verifies_cited_skills(self) -> None:
        playbook_text = PLAYBOOK_MD.read_text(encoding="utf-8")

        self.assertIn("Built-in IDE Slash Commands", playbook_text)
        self.assertIn("Explicit-Only Plugin Skills", playbook_text)
        self.assertIn("Auto-Triggered Domain & Process Skills", playbook_text)
        for cmd in BUILTIN_SLASH_COMMANDS:
            self.assertIn(cmd, playbook_text, f"Missing built-in command {cmd}")

        for skill in CITED_CORE_SKILLS:
            self.assertIn(skill, playbook_text, f"Missing cited skill {skill}")

        installed = _discover_installed_skills()
        if installed:
            # Verify cited review-team / mujoco-* / blender-creation and egm-* skills
            # match installed skill directories/names when running in the IDE container.
            cited_plugin_skills = set(CITED_CORE_SKILLS) | {
                "egm-review",
                "egm-review-loop",
                "egm-drift-report",
                "egm-brainstorm",
                "egm-draft",
                "egm-resolve",
                "egm-bootstrap",
                "systematic-debugging",
                "test-driven-development",
                "verification-before-completion",
                "requesting-code-review",
                "receiving-code-review",
            }
            missing_skills = sorted(cited_plugin_skills - installed)
            self.assertEqual(
                missing_skills,
                [],
                f"Playbook cites skills not found in installed directories: {missing_skills}",
            )


if __name__ == "__main__":
    unittest.main()
