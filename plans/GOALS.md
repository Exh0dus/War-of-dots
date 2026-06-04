# Battlefield AI Implementation Goals

## Product Goal

Turn the existing War of Dots simulation into an inspectable battlefield-intelligence
workbench and a complete headless agent-training prototype without replacing the
authoritative `wod_server.Environment` simulation.

## Goal 1: Make Battlefield State Legible

The live simulation must expose exact units, cities, terrain, orders, health, ownership,
and time. Derived battlefield channels must stay grounded in the exact unit IDs that
contributed to each value.

Acceptance:

- A `SimulationState` snapshot can be created from a live `Environment` without rendering.
- A named-channel battlefield tensor includes terrain, movement cost, force, ETA,
  force-by-time-window, relative force, threat, control, objective value, contested
  zones, and frontline probability.
- Hover inspection reports the selected cell's values and top contributing unit IDs.
- Derived channels are documented and tested.

## Goal 2: Deliver a Usable Interactive Intelligence Viewer

The user must be able to start one command, watch a real simulation, inspect overlays,
see live textual explanations in a scrolling console, export snapshots, and toggle
learning.

Acceptance:

- `python run_interactive.py` starts a local real simulation with agents issuing grounded
  commands.
- F1 and number keys expose every required Phase 1 overlay.
- Time windows can be changed live; pause, single-step, hover inspection, snapshot export,
  and unit contribution display work.
- A persistent on-screen scrolling console explains commands, captures, losses, selected
  fields, exports, and learning updates.
- The `L` key enables/disables online doctrine adaptation and visibly reports changes.

## Goal 3: Deliver Headless Matches, Baselines, Scoring, and Replay

The same simulation and feature system must run without Pygame and support repeatable
agent experiments.

Acceptance:

- `python run_headless.py` runs a complete match and writes result/replay artifacts.
- Random, greedy-objective, and front-reinforcer agents only issue validated commands.
- Results contain win/loss, objective control, losses, production, force/control, front
  stability, breakthrough, command, and invalid-command metrics.
- `python run_tournament.py` runs round-robin matchups and writes JSON/CSV summaries.
- `python view_replay.py` replays a headless match with the same overlays and inspection UI.

## Goal 4: Make Learning Operable

Learning must be an actual runnable workflow, while deliberately remaining a transparent
doctrine/evolution prototype rather than pretending to be a trained ML model.

Acceptance:

- Doctrine parameters affect front-reinforcer behavior and can be saved/loaded.
- `python run_learning.py` evolves a doctrine population through real headless matches.
- Generation reports and the best doctrine are persisted.
- The interactive viewer can toggle a lightweight online hill-climbing learner after the
  user has validated the feature overlays.

## Goal 5: Keep the System Maintainable and Verifiable

Acceptance:

- Feature extraction, simulation adaptation, commands, agents, visualization, headless
  execution, replay, and learning live in separate modules.
- Existing network client/server entry points remain usable.
- Unit and integration tests cover ETA, terrain effects, force signs, fronts, command
  validation, agents, snapshot serialization, and headless execution.
- README instructions are sufficient to install, run, inspect, train, and replay.
