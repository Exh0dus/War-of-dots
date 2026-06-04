# Phase 1 Implementation Plan: Battlefield Instrumentation

## Existing-System Findings

- `wod_server.Environment` is the authoritative simulation and already owns terrain,
  cities, players, troops, movement, combat, capture, vision, and border influence.
- Troops and cities expose stable in-process IDs through their `id` attributes.
- The native terrain/control grid is `65 x 36` (`ROWS + 1` by `COLS + 1`) at 20 world
  units per cell, making it an appropriate first analysis grid.
- The network client receives fog-filtered tuples and therefore cannot build complete
  battlefield intelligence on its own. A local integrated viewer can inspect the real
  environment without weakening normal fog-of-war networking.
- Existing units have one type. The adapter will expose them as `infantry` and document
  inferred attack, defense, speed, vision, and range values.

## Architecture

### Simulation Adapter

Create `war_ai/sim` dataclasses for terrain, units, buildings, objectives, commands,
legal actions, and complete snapshots. `EnvironmentAdapter` will:

- convert a live `Environment` into immutable serializable state;
- preserve exact unit/city IDs;
- validate and apply agent/manual commands through the environment's path APIs;
- track ticks, time, captures, deaths, production, and command events;
- seed environment creation for repeatable headless runs.

### Battlefield Feature Builder

Create a `BattlefieldTensorBuilder` on the native grid. It will produce NumPy arrays for:

- terrain type and movement cost;
- friendly/enemy density and total force;
- minimum friendly/enemy ETA;
- friendly/enemy force available by 5, 15, 30, and 60 seconds;
- relative force and force ratio now/by time;
- friendly/enemy threat and control;
- objective value, contested control, and frontline probability.

ETA will use a vectorized terrain-adjusted distance approximation. Destination terrain,
unit speed, and the simulation's actual movement rate affect arrival time; mountain cells
are unreachable. This deliberately follows the spec's allowed approximate first step and
keeps live overlays responsive.

### Unit-Exact Contributions

A contribution index will map `(field, grid_x, grid_y)` to unit contribution values.
Force, ETA, projected force, threat, and control fields will all expose contributors.
Hover inspection will show the strongest contributors and ETA source unit.

### Front Extraction

Connected components over meaningful contested/frontline cells will become
`FrontSegment` objects. Each segment will include:

- cells, center, and length estimate;
- friendly/enemy force now and by time window;
- nearby exact unit IDs and objective IDs;
- terrain defensibility, collapse risk, and breakthrough opportunity.

### Snapshot Export

An exporter will write:

- JSON state/front/metadata files;
- compressed NPZ named-channel tensors;
- a timestamped run directory reusable without the live game.

## Interactive Viewer

Create a single-process Pygame viewer around the real environment:

- cached terrain layer;
- live units, cities, orders, selections, and agent commands;
- transparent named heatmaps and frontline rendering;
- hover/click inspection;
- a right-side scrolling console and a compact legend/status panel;
- optional autonomous agents and manual movement for player 0.

Controls:

- `F1`: toggle intelligence UI
- `1` movement cost
- `2` friendly force
- `3` enemy force
- `4` relative force for the active time window
- `5` friendly ETA
- `6` enemy ETA
- `7` friendly threat
- `8` enemy threat
- `9` control/contested
- `0` front segments
- `[` / `]`: previous/next time window
- `U`: unit contribution mode
- `P`: pause/unpause
- `N`: single step
- `E`: export snapshot
- `L`: toggle online learning
- `A`: cycle player-0 control between human and baseline agents
- left click: select friendly unit/city or inspect a cell
- right click: issue a move/rally order for the selected object

## Verification

- Unit tests use small direct `SimulationState` fixtures for exact expected feature values.
- Integration tests create seeded real environments and exercise adapter commands/steps.
- A dummy SDL video driver smoke test opens and renders the live viewer for several frames.
- Manual verification captures a screenshot showing an active overlay and console.
