"""Cross-platform automated setup helper for RELUT MCP server and skill installation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


def _find_repo_root(start: Path | None = None) -> Path:
    candidates = [start] if start is not None else [Path.cwd(), Path(__file__).resolve().parents[2]]
    for c in candidates:
        cur = c.resolve()
        for p in [cur, *cur.parents]:
            if (p / "pyproject.toml").exists() and (p / "src" / "relut" / "mcp_server.py").exists():
                return p
    return Path(__file__).resolve().parents[2]


def _check_binary(name: str) -> str | None:
    return shutil.which(name)


def _merge_mcp_json(config_path: Path, server_name: str, entry: dict) -> tuple[bool, str]:
    """Safely merge an MCP server entry into a JSON config file without clobbering existing entries."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    data: dict = {}
    if config_path.exists():
        raw = config_path.read_text(encoding="utf-8").strip()
        if raw:
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                return False, f"Skipped {config_path} (invalid JSON: {exc})"
        backup = config_path.with_suffix(config_path.suffix + ".bak")
        if not backup.exists():
            shutil.copy2(config_path, backup)

    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        return False, f"Skipped {config_path} ('mcpServers' is not an object)"

    servers[server_name] = entry
    config_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return True, f"Configured MCP server '{server_name}' in {config_path}"


def _install_skill(repo_root: Path, dest_dir: Path) -> tuple[bool, str]:
    src = repo_root / "skills" / "relut"
    if not src.exists():
        return False, f"Skill source folder missing: {src}"
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dest_dir)
    return True, f"Installed RELUT skill to {dest_dir}"


def _detect_targets(home: Path) -> tuple[list[Path], list[Path]]:
    """Detect existing AI agent config files and skills directories."""
    mcp_configs: list[Path] = []
    skill_dirs: list[Path] = []

    # Antigravity
    agy_dir = home / ".gemini" / "antigravity"
    if agy_dir.exists():
        mcp_configs.append(agy_dir / "mcp_config.json")
        skill_dirs.append(agy_dir / "skills" / "relut")

    # Claude Code / Claude CLI
    claude_dir = home / ".claude"
    if claude_dir.exists() or (home / ".claude.json").exists():
        mcp_configs.append(home / ".claude.json")
        skill_dirs.append(claude_dir / "skills" / "relut")

    # Cursor
    cursor_dir = home / ".cursor"
    if cursor_dir.exists():
        mcp_configs.append(cursor_dir / "mcp.json")
        skill_dirs.append(cursor_dir / "skills" / "relut")

    # Codex
    codex_dir = home / ".codex"
    if codex_dir.exists():
        skill_dirs.append(codex_dir / "skills" / "relut")

    # Claude Desktop (Windows / macOS)
    appdata = Path.home() / "AppData" / "Roaming" / "Claude"
    mac_claude = Path.home() / "Library" / "Application Support" / "Claude"
    if appdata.exists():
        mcp_configs.append(appdata / "claude_desktop_config.json")
    elif mac_claude.exists():
        mcp_configs.append(mac_claude / "claude_desktop_config.json")

    return mcp_configs, skill_dirs


def run_setup(
    repo_root: Path | None = None,
    install_deps: bool = True,
    configure_mcp: bool = True,
    install_skills: bool = True,
    extra_mcp_config: Path | None = None,
    extra_skill_dir: Path | None = None,
) -> dict:
    """Install/verify RELUT, register the MCP server, install the relut skill, and run health checks."""
    root = _find_repo_root(repo_root)
    py_exe = sys.executable
    actions: list[str] = []
    warnings: list[str] = []

    if install_deps:
        cmd = [py_exe, "-m", "pip", "install", "-e", str(root)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            actions.append(f"Installed editable package from {root}")
        else:
            warnings.append(f"pip install -e . failed: {proc.stderr.strip()[:400]}")

    ffmpeg_path = _check_binary("ffmpeg")
    ffprobe_path = _check_binary("ffprobe")
    if not ffmpeg_path or not ffprobe_path:
        warnings.append(
            "ffmpeg/ffprobe not found on PATH. Install with: "
            "winget install Gyan.FFmpeg (Windows) | brew install ffmpeg (macOS) | sudo apt install ffmpeg (Linux)"
        )

    mcp_entry = {
        "command": py_exe,
        "args": ["-m", "relut.mcp_server"],
        "cwd": str(root),
    }

    home = Path.home()
    det_mcp, det_skills = _detect_targets(home)
    if extra_mcp_config is not None:
        det_mcp.append(extra_mcp_config)
    if extra_skill_dir is not None:
        det_skills.append(extra_skill_dir)

    configured_mcp: list[str] = []
    if configure_mcp:
        seen_m: set[Path] = set()
        for cfg in det_mcp:
            resolved = cfg.resolve()
            if resolved in seen_m:
                continue
            seen_m.add(resolved)
            ok, msg = _merge_mcp_json(cfg, "relut", mcp_entry)
            if ok:
                actions.append(msg)
                configured_mcp.append(str(cfg))
            else:
                warnings.append(msg)

    installed_skills: list[str] = []
    if install_skills:
        seen_s: set[Path] = set()
        for sdir in det_skills:
            resolved = sdir.resolve()
            if resolved in seen_s:
                continue
            seen_s.add(resolved)
            ok, msg = _install_skill(root, sdir)
            if ok:
                actions.append(msg)
                installed_skills.append(str(sdir))
            else:
                warnings.append(msg)

    # Verify MCP server module imports cleanly
    mcp_ok = False
    mcp_error = None
    try:
        import relut.mcp_server as srv
        mcp_ok = srv.mcp is not None
    except Exception as exc:
        mcp_error = str(exc)
        warnings.append(f"MCP server import check failed: {exc}")

    return {
        "ok": mcp_ok and bool(ffmpeg_path) and bool(ffprobe_path),
        "repo_root": str(root),
        "python": py_exe,
        "ffmpeg": ffmpeg_path,
        "ffprobe": ffprobe_path,
        "mcp_import_ok": mcp_ok,
        "mcp_error": mcp_error,
        "mcp_config_snippet": {"mcpServers": {"relut": mcp_entry}},
        "configured_mcp_files": configured_mcp,
        "installed_skill_dirs": installed_skills,
        "actions": actions,
        "warnings": warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Configure RELUT MCP server and skill for your AI agent.")
    parser.add_argument("--no-install", action="store_true", help="Skip pip install -e .")
    parser.add_argument("--no-mcp", action="store_true", help="Skip writing MCP config files")
    parser.add_argument("--no-skill", action="store_true", help="Skip copying skills/relut")
    parser.add_argument("--mcp-config", type=Path, default=None, help="Additional MCP config JSON path to update")
    parser.add_argument("--skill-dir", type=Path, default=None, help="Additional skill target directory")
    args = parser.parse_args()

    result = run_setup(
        install_deps=not args.no_install,
        configure_mcp=not args.no_mcp,
        install_skills=not args.no_skill,
        extra_mcp_config=args.mcp_config,
        extra_skill_dir=args.skill_dir,
    )
    print(json.dumps(result, indent=2))
    if not result["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
