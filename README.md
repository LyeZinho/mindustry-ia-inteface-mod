# Mimi Gateway: a Mindustry mod that lets a program play

`mimi-gateway` is a Mindustry mod. It opens a TCP socket inside the game, sends the state of
the game as JSON and takes commands (build, move units, attack, talk in the chat). It is the
game side of [MiMi](https://github.com/devscafecommunity/mimi)'s Mindustry module.

```
a program (MiMi) <-- TCP, JSON lines --> mimi-gateway (in the game) <--> the game world
```

## What is in this repository

| Path | What it is |
|------|------------|
| `mod.hjson`, `scripts/main.js` | The mod, version 1.0.7 |
| `API_DOCUMENTATION.md` | The protocol: the state the mod sends and the commands it takes |
| `mindustry_ai/`, `train.py`, `tests/` | An earlier reinforcement-learning experiment in Python. It does not connect to the game: its game client, state reader and action executor are placeholders |

## Install

Copy this folder (or only `mod.hjson` and `scripts/`) into the game's mods folder as
`mimi-gateway`, then start the game:

- Linux: `~/.local/share/Mindustry/mods/`
- Linux (Flatpak): `~/.var/app/com.github.Anuken.Mindustry/data/Mindustry/mods/`
- Windows: `%appdata%/Mindustry/mods/`
- macOS: `~/Library/Application Support/Mindustry/mods/`

For a dedicated server, the folder is `config/mods/` beside `server-release.jar`.

The log shows `[Mimi Gateway] Servidor iniciado na porta 9000` when the mod is listening.

## The protocol in short

- TCP on `localhost:9000`, one client, one message per line. A file `mimi_port.txt` in the
  game's working directory holds another port.
- The mod sends the state every 10 game ticks: resources, power, the core, the wave, enemies,
  units, buildings and the tiles around the core.
- The client sends `COMMAND;argument;argument`. Commands that change the game (`BUILD`,
  `DELETE`, `UPGRADE`, `ATTACK`, `UNIT_MOVE`, `MSG`, ...) are not answered: their effect shows
  in the next states. Queries (`SCAN_ORES`, `GET_BUILD_CANDIDATES`, `GET_THREAT_MAP`,
  `GET_POWER_NETWORK`, `CHECK_BLOCKED`) are answered with one JSON line that has a `cmd` field.

[API_DOCUMENTATION.md](./API_DOCUMENTATION.md) has every field and command.

## Tested with

Dedicated servers of build 146 and of v159.6, with Java 17: the mod loads, a client connects
and the state arrives as JSON, about five times a second. On v159.6, `MSG` was logged by the
server and a wall placed with `BUILD` showed up in the next state; on build 146 only `MSG` was
tried. The mod has not been tried in the game with a window.

Known limits, found on v159.6:

- `BUILD` takes tiles counted from the core (`x = tile - core + 15`), while
  `GET_BUILD_CANDIDATES` answers with tiles of the map.
- On a map without the ores the mod knows by name, `SCAN_ORES` finds none.
- The items in `resources` depend on the planet of the map.
- `BUILD` and `PLAYER_BUILD` charge the block's real cost and only place it after a
  delay the mod estimates from that cost (1.5 s to 10 s): `mindustry.gen.Call` has no
  `constructBlock` reachable from a script, so this is not Mindustry's own construction
  animation.
- `PLAYER_BUILD` needs a spawned player unit; on the dedicated server tried here it
  never spawned (`[Mimi Gateway] PLAYER_BUILD: player unit não encontrada`), unrelated
  to the cost and delay fix. Not fixed yet.

## License

MIT, see [LICENSE](./LICENSE).
