# Invisibility Cloak

Domain language for the live camera invisibility-cloak and player-cloning application.

## Language

**Background**:
A clean reference image of the empty room captured when no **Cloak** or player is in front of the camera, kept frozen by default or updated only outside masked regions.
_Avoid_: Wallpaper, static frame, room photo

**Cloak**:
A plain cloth of one strong colour held by a player so that its pixels are replaced by the **Background**.
_Avoid_: Cape, green screen, cloth target

**Cloak Mode**:
The state in which **Cloak** pixels are continuously replaced by the **Background** in the live video.
_Avoid_: Vanish mode, invisibility state

**Clone**:
A cut-out player snapshot captured automatically on a timer (or manually) in **Clone Mode**, drawn behind newer **Clones** and the live player while fading out over time.
_Avoid_: Ghost, echo, duplicate

**Clone Mode**:
An independently toggleable state that captures and renders **Clones** on top of the live video, usable with or without **Cloak Mode**.
_Avoid_: Ghost mode, trail mode

**Cloak Vanished Rate**:
The share of hand-marked true **Cloak** pixels in a test frame that were replaced by the **Background**.
_Avoid_: Recall, vanish score, cloak accuracy

**False Replacement Rate**:
The share of non-**Cloak** pixels in a test frame that were wrongly replaced by the **Background**.
_Avoid_: False positive rate, room error, bleed
