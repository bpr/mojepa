# CLAUDE.md

> **Note:** Project architecture and coding standards are defined in
> [AGENTS.md](./AGENTS.md).

@AGENTS.md

This file holds what is specific to Claude Code: how to work in this
repository. Commands and everything about the code itself are in
AGENTS.md.

## Workflow

- Load the `mojo-syntax` skill before writing or reviewing Mojo, together
  with this repository's `mojo-code-style` skill, and
  `mojo-docstring-style` for doc strings. Add `mojo-gpu-fundamentals` for
  GPU code. The Modular skills are installed from `~/src/mojo/repos/skills`
  by symlinks in `~/.claude/skills/`; `git pull` there to update them. The
  style skills live in `.claude/skills/` and say how to refresh their
  copies of the guides.
- Run single test files while iterating; run `pixi run test` and
  `pixi run format` before calling a change done.
- After a change to `../minigrad`, run its tests as well, and follow its
  own CLAUDE.md.
- Ask the user before any training run or other sustained GPU work, and
  check first which machine this is (AGENTS.md, Long runs).
- Keep `commit_msg.txt` current: under 20 words, covering exactly the
  uncommitted changes. It is not in git. Never add a Co-Authored-By line.
