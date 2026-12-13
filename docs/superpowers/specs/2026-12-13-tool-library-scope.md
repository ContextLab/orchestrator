# Tool library: what the tools promise (scope addendum)

Added 2026-12-13, after five review rounds kept widening the work. It states what a tool in the
library guarantees and what it does not, so that fixes and reviews have a line to work to. It adds
nothing to the design in `2026-12-11-tool-library-design.md`; it fixes the reading of its
Constraints section. The owner approved this reading on 2026-12-13.

## What every tool promises

1. **It does its job.** Called for its ordinary purpose with ordinary input, it returns a correct,
   useful result. This comes first, and is checked by running the tool and reading its output.
2. **Path arguments stay in the workspace.** A path the caller passes is resolved through
   `ToolContext.path()`; one that leads outside is refused.
3. **Failures are clear.** A failure is a `ToolError` that says what failed and what to do. No raw
   exception reaches the model. File-system errors (`OSError`) are turned into a `ToolError` in one
   shared place, not tool by tool.
4. **Secrets come from the environment** and are redacted in errors and run records.
5. **Output is bounded** (about 20,000 characters, or a stated file size).

## Code tools

The tools in `CODE_TOOLS` run a program or code as the user. A pipeline a model drafts cannot use
them; a person who writes one into a pipeline has chosen to run that program. For these tools:

- Promises 1 to 5 hold for the tool's own arguments, and no argument is passed through a shell or
  can add a program option.
- **Nothing is promised about what the program then does.** TeX, pandoc, git, pytest, a notebook
  kernel or a shell command can read and write whatever the user can. The docstring says so in one
  sentence. The tool does not try to sandbox the program, search the workspace for links, or
  describe which engine honours which restriction.

## Out of scope

- A workspace that already holds hostile files (planted links, loops, config files of the programs
  a code tool runs). Cheap, certain protections stay (`part_file` for the files a tool itself
  writes; `biber --noconf`; no `latexmk`); searches and heuristics do not.
- Rare file-system states (unreadable or unlistable folders, names too long, half-finished moves on
  read-only parents): covered by promise 3 only. No per-tool handling, no exhaustive test tables.
- DNS rebinding and a page's own sub-requests in the browser tool (documented limit).

## How work is judged ready

- Every tool has been run directly, through a real pipeline, for its ordinary purpose, and its
  output examined (figures and PDFs opened, numbers checked by hand).
- The test suite, linter and docs build pass on the supported Pythons.
- One review against this addendum finds nothing Important. Minor findings are listed for the
  owner, not fixed first.
