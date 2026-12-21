# Contributing

Keep changes small, tested, and honest.

## Dev setup

```bash
python -m pip install -e .
python -m pytest -q tests/
```

On Windows PowerShell 5.1, chain commands with `;` rather than `&&`.

## Adding a new camera Log profile

1. Subclass `LogProfile` in `src/relut/color/profiles.py`.
   - Set `name`, `display_name`, `gamut_name`, `primaries_xy`, `white_xy`, `default_max_linear`, `default_display_gain`.
   - Implement `log_to_linear(p)` and `linear_to_log(r)` in `float64`.
2. Register it in `LOG_PROFILE_REGISTRY`, add friendly spellings to `PROFILE_ALIASES`, and flip `supported=True` in `PLANNED_PROFILES`.
3. Add it to `SupportedProfile` in `src/relut/mcp_server.py`.
4. Add curve invertibility and canonical round-trip tests in `tests/test_profiles.py`.
5. Update the profile lists in `README.md` and `skills/relut/SKILL.md`.

## Changing MCP tools or docs

`tests/test_goal_workflow.py` asserts that the registered tool set on `relut.mcp_server.mcp` stays in sync with `SKILL.md` and `init_prompt.md`. If you rename or remove a tool, update the docs and test in the same change.

## Guidelines

- Don't commit large video files, `runs/`, `cache/`, or `.pt` checkpoints (covered by `.gitignore`).
- Always check `cv2.imwrite` return values and validate array shapes/finiteness on public functions.
- Prefer plain, concise docstrings and comments over marketing language.
