# MiMi bot client — phase 1 spike (join as a real network player)

## What this proves

A standalone headless Java program can join a real Mindustry server as a
genuine network client — the same handshake a human player's game uses — and
be listed as a connected player, not a server-side fake:

```
[I] Players: 1
[I]  [P] MiMi / ID: AAAAAAAAAAAAAAAAZSLfaQ== / IP: 127.0.0.1
```

Verified headless against `server-release.jar` v159.6 with the `mimi-gateway`
mod loaded, on a scratch port (not a live game).

## How it works

Reuses the real `mindustry.net.*`/`arc.net.*` classes from the official
server jar (same classes the real client uses for networking — no
hand-reimplemented wire protocol), driving the low-level connect/join
handshake directly instead of going through `mindustry.core.NetClient`.

`NetClient` assumes a full client UI (`Vars.ui`, scene widgets, dialogs) that
does not exist headless and crashes on the very first packet otherwise. Two
things make this work without one:

1. Packet listeners this spike actually needs (`Connect`, `Disconnect`,
   `StreamBegin`, `WorldStream`) are overridden with minimal versions that
   keep only the essential logic (send `ConnectPacket`, run
   `NetworkIO.loadWorld`, call `Call.connectConfirm()`) and drop every
   UI-only side effect (`ui.join.hide()`, loading screen labels...).
2. `mindustry.net.Net`'s own stream-reassembly code (not `NetClient`) checks
   `ui.loadfrag.showingProgress()` on **every chunk** of the world download,
   unconditionally — this is not avoidable by overriding listeners. `Vars.ui`
   is allocated without running its real constructor (which needs a graphics
   backend we don't have), with only the one field actually touched given a
   real, harmless instance.

## Known limitations (expected, scoped out of this spike on purpose)

- Real movement is proven, but not yet goal-directed: `update()` drives the
  unit in a slow circle via `Call.clientSnapshot` (the same packet the real
  client sends every tick to report its unit's position), just to prove the
  path from "bot process" to "visibly moves on the server" end to end.
  Verified headless: the unit's own `x`/`y` (read live through the server's
  `js` console) moved continuously and consistently over several seconds
  while the bot ran, e.g. `(1319, 753) -> (1312, 790) -> (1271, 819) ->
  (1306, 721) -> (1204, 739)`.
- Real building is proven too, and a fixed one-off, not a decision yet:
  `update()` queues one `BuildPlan` (a copper-wall, two tiles from the unit)
  onto the unit's own `plans` queue and reports it every `clientSnapshot` —
  the exact mechanism a real client uses, no server-side shortcut. Verified
  headless: `Vars.world.tile(118, 73).build` became a real
  `Building[118,73]:copper-wall` a few seconds after the plan was queued,
  and the core's copper stock was spent for it.
- No AI yet: both the movement pattern and the build plan are fixed, not a
  decision from anything mindustry-related in the MiMi side of the stack.
- A chat message broadcast by the server throws a swallowed
  `NullPointerException` (`ui.chatfrag` is null) — harmless (the connection
  stays open), not yet fixed.
- The two reflection-based workarounds (`Unsafe.allocateInstance`, forcing
  private fields) are deliberately narrow and commented, but are still
  reflection hacks around an engine that was never designed to run this way
  headless; expect more of the same kind of fix as more of the real game
  loop is exercised (physical movement, building, combat).
- Not yet wired to MiMi's AI: this is the connection layer only.

## Next (not yet started)

- Replace the fixed circling/build pattern with real steering + building
  decisions from an AI (reuse the mimi play decide() loop already used by
  `mimi play mindustry` and the desktop app's own play-together button).
- Bridge this client to that decision loop, the same way `modules/mindustry`
  already talks to the gateway mod today.
- Decide whether this replaces the current TCP/JSON gateway bridge entirely,
  or the two coexist (gateway for reading state cheaply, this client purely
  for being visibly, verifiably present as a player).

## Running it

```
./gradlew run --args="<host> <port>"
```

Needs `libs/server-release.jar` (the official headless server jar for the
Mindustry version being joined) placed there manually — not committed, it is
a large third-party binary; download it from
`https://github.com/Anuken/Mindustry/releases`.
