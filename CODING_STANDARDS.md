# Coding Standards

Judgement-call standards for reviewing PRs in `mkarimdev/invisibility-cloak`.
*(Mechanical rules — `# Owner:` headers, syntax, pure-CV boundaries, no raw videos — are enforced automatically by `python scripts/check_repo.py` in CI.)*

## 1. Interface & Domain Fidelity
- **Match `docs/INTERFACES.md`:** Functions must accept and return the documented types and shapes (`uint8` BGR frames, `uint8` `0/255` raw masks, `float32` `0.0..1.0` alpha masks, `list[tuple[low, high]]` for `hsv_ranges`).
- **Use `GLOSSARY.md` vocabulary:** Use canonical terms (**Background**, **Cloak**, **Cloak Mode**, **Clone**, **Clone Mode**) in function names, docstrings, and UI text.

## 2. Attribution & Scope
- **Student ownership:** Include the owner's name in the `# Owner:` header and in the module's primary function/class or docstring.
- **Keep PRs scoped:** Only edit the files belonging to your assigned part unless coordinating an interface change with the Integrator.

## 3. Code Quality & Performance
- **Small, single-purpose functions:** Avoid duplicating logic across modules; keep nesting shallow with early returns.
- **Protect live FPS:** Never run `segment_tools.person_prob` on every frame; run it only on clone capture frames and verify frame time with `time.perf_counter()`.
- **Document non-obvious `why`:** Add brief docstrings to public functions and explain non-obvious thresholds or OpenCV parameters.
