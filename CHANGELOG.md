# Changelog

All notable changes to this project are documented in this file.
Updated automatically via `python scripts/release.py`.

## [0.2.0] - 2026-11-27

### Added
- complete Invisibility Cloak pipeline and evaluation harness
- merge Ticket #6 Trick Recorder and Evaluation Harness
- add trick recorder, REC HUD indicator, and 20-clip evaluation harness
- merge Ticket #5 Clone Mode and Fading Clones
- merge Ticket #3 Cloak Polish
- merge Ticket #4 Any Colour t-key sampling
- implement cloak mask cleanup, temporal smoothing, and debug view
- implement Clone Mode, Fading Clones, and independent mode toggles
- implement live t-key cloak colour sampling and red hue wrap-around (#4)
- merge Ticket #2 Smallest Working Version
- implement smallest working version for live cloak and background capture

### Performance
- use ROI cv2.blendLinear for 6x faster clone and cloak blending

### Fixed
- sample adaptive S/V bounds around cloak patch (prevents skin bleed)
- apply code-review standards and spec fixes
- address code-review findings on owner docstrings, process_frame, thresholds, and sparse GT alignment
- clear mask_history on t-key colour change

### Chore
- update repo owner to mkarimdev and remove CODEOWNERS
- add CI guardrails, coding standards, and cached lab docs
- add CODEOWNERS requiring maintainer review

### Documentation
- define module interfaces and data contracts
- add domain glossary and one-page plan
- clarify maintainer-only PR merge rule

## [0.1.0] - 2026-11-25

### Chore
- Initial repository organization, workflow documentation, and release tooling.
