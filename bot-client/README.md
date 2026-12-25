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

- Real movement and building are both proven, now driven over a small TCP
  control channel instead of a fixed pattern: `MOVE x y` steers the unit
  toward a world position, `BUILD block x y` queues one build plan, both
  through the exact same mechanisms as before (`Call.clientSnapshot`
  reporting position, the unit's own `plans` queue). Verified headless:
  `MOVE 1600 700` moved the unit there (`x=1597 y=698` a few seconds later),
  then `BUILD copper-wall 157 52` produced a real
  `Building#211[157,52]:copper-wall` and spent the core's copper.
- Picking *where* to build still needs a clear tile: the control channel
  does not check buildability, same as a real player's click would still
  need a sane target. A forest tile rejected a build silently (no plan ever
  completed) during testing; this is normal Mindustry behaviour, not a bug
  in the control channel.
- No AI yet: whatever drives the control channel today is me, by hand, over
  a raw socket. Nothing in the MiMi stack sends these commands yet.
- A chat message broadcast by the server throws a swallowed
  `NullPointerException` (`ui.chatfrag` is null) — harmless (the connection
  stays open), not yet fixed.
- The two reflection-based workarounds (`Unsafe.allocateInstance`, forcing
  private fields) are deliberately narrow and commented, but are still
  reflection hacks around an engine that was never designed to run this way
  headless; expect more of the same kind of fix as more of the real game
  loop is exercised (physical movement, building, combat).
- Not yet wired to MiMi's AI: this is the connection layer only.

## Control protocol

The bot opens a newline-delimited TCP control port at `<game port> + 1`
(e.g. game on 6567 -> control on 6568), independent of the game protocol
itself:

```
MOVE <x> <y>            -- steer toward this world position
BUILD <block> <x> <y>   -- queue one build plan at this tile
STATUS                  -- one-line reply with position/building state
```

## Next (not yet started)

- Replace manual socket commands with real decisions from an AI (reuse the
  mimi play decide() loop already used by `mimi play mindustry` and the
  desktop app's own play-together button) -- wire a Rust client for this
  same control protocol into `modules/mindustry`.
- Buildability checks before sending BUILD (air tile, in range, affordable),
  so a bad target fails loudly instead of silently never completing.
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
