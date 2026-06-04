# War-of-dots
DISCLAIMER: All credit goes to the original War of dots (https://warofdots.net/). This is a simple barebones war simulation built in python with pygame.

INSTRUCTIONS TO PLAY:
=====================
 - start server and enter number of players
 - enter port, just enter 0, use other numbers when you think other people are playing the game on the same lan/router/network
 - should say waiting for players, will connect with first `PLAYERS` (number of players you entered) number of clients
 - start the clients, a pygame window will pop up, ignore that for now that is where you play the game, find the console/command prompt that pops up with it
 - on each client type in the ip address then the port number you typed in the server (e.g. '0')
 - start playing by going back to the pygame window, have fun!

DESCRIPTION:
============

Terrain:
--------
Water: 
light blue, speed debuf and attack debuff better vision

Plains: 
green

Forest: 
dark green, speed debuf and attack debuff worst vision

Hills: 
light grey, speed debuff and attack buff, buffs vision of troop when on

Mountains: 
dark grey, can't be traversed

Cities:
-------
have a position
have a timer that is incrmented each frame
have an owner (player)
have a path that troops produced there are given

timer is constantly evaluated and when is lower than `x` city produces a troop under owner and gives it the cities path
x is lower the less troops/city

flag is drawn on owned cities in color of owner

applys vision and border influence

Troops:
-------
have health, a path, a position and an owner

heal based on distance to nearest city and based on enemy border obstruction

if path, move towards first item (target) any colisions corected fully with troops of the same owner then if the result if valid (not on mountain and not less than x distance of player) commit
if no path to follow slowly correct collisions with other troops + 1 unit

attack nearest enemy

applys vision and border influence

Vision:
-------
flags, cities and terrain can be seen no matter what
troops and the players border are not drawn under vision

influenced by troops and owned cities

Border:
-------
mainly visual, if player has territory between enemy troops and city (e.g. encircled) the enemy troops get a healing debuff

influenced by troops and owned cities

Players:
--------
have starting position, color, troops, and vision and border grids

troops and cities paths are controlled by client

Strategy:
---------
# TODO - ADD STRATEGY INFO

Controls:
---------
Inputs:

Mouse Left-Click (Hold),     
-
Select/Draw,   Selects a player-owned troop (best) or city (best_city) and initiates path drawing.

Mouse Right-Click (Hold),    
-
Pan,           Activates camera movement; offsets camx and camy based on mouse displacement.

Mouse Wheel Up / Button 4,   
-
Zoom In,       Increments zoom_idx and scales the viewport toward the cursor position.

Mouse Wheel Down / Button 5, 
-
Zoom Out,      Decrements zoom_idx and scales the viewport away from the cursor position.

Space Bar,                   
-
Confirm Path,  Commits current paths and city_paths to player_input for server transmission and clears local path buffers.

Key: C,                      
-
Clear Paths,   Flushes all pending paths and city_paths without submitting them to the server.

Key: P,                      
-
Toggle Pause,  Toggles the pause state; interrupts event processing and signals the server to pause/unpause. Requres both players signalling to stop the simulation.


Battlefield Intelligence Workbench
==================================

The repository now includes a complete inspection and agent-training layer around the real
`wod_server.Environment` simulation. The original network server/client still work, while the
new local viewer removes the server/client setup burden when inspecting AI fields.

Install
-------

```powershell
uv sync
```

Run the live game and overlays
------------------------------

```powershell
uv run python run_interactive.py
```

The live viewer starts a real local simulation with `front_reinforcer` versus
`greedy_objective`. Unit and city orders bind to exact live entity IDs. The right side of the
window is a scrolling console that reports commands, captures, losses, production, exports,
and learning updates.

Useful alternatives:

```powershell
uv run python run_interactive.py --agent-a human
uv run python run_interactive.py --agent-a front_reinforcer --agent-b random
```

Live/replay controls:

```text
F1       toggle battlefield intelligence overlay
1        terrain movement cost
2 / 3    friendly / enemy force density
4        relative force at selected time window
5 / 6    friendly / enemy ETA
7 / 8    friendly / enemy threat
9        contested control
0        front-line segments and risk labels
F        cycle projected friendly/enemy/relative force
C        cycle friendly/enemy/contested control
O        objective-value field
[ / ]    previous / next time window (now, 5s, 15s, 30s, 60s)
U        show/hide exact contributing unit IDs in hover details
P / N    pause / single step
E        export the current raw state, fronts, and NPZ channels
L        enable/disable online doctrine hill-climbing
A        cycle player 0 between human, front, greedy, and random control
Tab      switch analysis perspective
PageUp/PageDown, mouse wheel over panel
         scroll the text console
left click
         select a player-0 unit/city/front or inspect a cell
right click
         issue an exact-unit movement or city rally order
```

Headless matches and replay
---------------------------

```powershell
uv run python run_headless.py --max-ticks 4500
uv run python view_replay.py runs/latest/replay.jsonl
```

For periodic raw/tensor exports during a headless run:

```powershell
uv run python run_headless.py --snapshot-interval 450 --snapshot-root runs/batch_snapshots
```

The result JSON contains objective, force, control, losses, production, front stability,
breakthrough, command, and invalid-command metrics. Replays store raw grounded states and
recompute current overlays when viewed.

Tournaments
-----------

```powershell
uv run python run_tournament.py `
  --agents random,greedy_objective,front_reinforcer `
  --scenarios scenarios/basic_01.json,scenarios/symmetric_front.json `
  --games-per-matchup 2 `
  --output runs/tournament_001
```

Outputs include per-match JSON, replay JSONL, `summary.json`, and `summary.csv`.

Learning
--------

After validating the overlays, press `L` in the live viewer to turn on transparent online
doctrine adaptation. For repeatable offline evolution:

```powershell
uv run python run_learning.py `
  --population 6 `
  --generations 3 `
  --output runs/learning_001
```

The learner evaluates bounded doctrine parameters through real headless matches, saves each
generation, and writes `best_doctrine.json`. Load it into a match with:

```powershell
uv run python run_headless.py --doctrine-a runs/learning_001/best_doctrine.json
```

Snapshot format
---------------

Pressing `E` writes a timestamped folder under `runs/snapshots`:

```text
metadata.json
state.json
fronts.json
channels.npz
```

The state includes exact units, cities, objectives, terrain, orders, health, and ownership.
The NPZ contains every named tensor channel.

Tests
-----

```powershell
uv run python -m unittest tests/war_ai_test.py -v
uv run python -m unittest discover -s tests -p "*_test.py" -v
```

The legacy `post_office_test.py` additionally requires a native SpatiaLite library and a
configured `SPATIALITE_LIBRARY_PATH`; it is unrelated to the battlefield simulation.

Implementation plans
--------------------

The saved goals and detailed implementation plans are in:

- `plans/GOALS.md`
- `plans/PHASE_1_IMPLEMENTATION.md`
- `plans/PHASE_2_IMPLEMENTATION.md`



