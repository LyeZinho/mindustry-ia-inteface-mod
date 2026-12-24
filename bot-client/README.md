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

- No movement, building, or combat input sent from the bot yet: joining now
  gives MiMi a real unit (`Team.sharded`, a `poly` spawned at the core —
  `scripts/main.js`'s `PlayerJoin` hook special-cases her by name instead of
  setting her to spectator like a human), but nothing drives it. Verified
  headless: `status` shows `1 units / 0 enemies` and `[P] MiMi` under
  `Team.sharded`, not the spectator team.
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

- Take control of a real unit through the normal game systems (movement,
  building queue) instead of sitting idle.
- Bridge this client to MiMi's decision loop, the same way `modules/mindustry`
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
