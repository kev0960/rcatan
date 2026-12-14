"""Global Elo ratings for trained actors, from 4-player free-for-all games.

Usage: python -m train.elo [--focus LABEL] [--tables N] [--games G] [--anchor LABEL]

The participants are the networks listed in elo/networks.txt, one per line:
a run name under `checkpoints/` (its `actor_latest.pt`), a run directory or
an actor .pt (e.g. checkpoints/20261205-222940/actor_iter_900.pt). # starts
a comment. To rate a newly trained run, add a line and run this again.

By default each network X is the focus of N tables. With --focus LABEL only
that network gets tables scheduled. All ratings are still refit from all
valid results. A table is X and 3 other networks
picked at random, 4 different networks, playing G games (seat order rotated
so each network plays every seat equally often). So X plays at least N x G
games, plus the tables where it was picked as an opponent. Results go to
elo/tables.csv, keyed by the four checkpoints' labels and content hashes,
and are never replayed: after a network is added, this plays only its N
tables. A table with a checkpoint whose file changed (a run that kept
training) is dropped and played again.

The ratings are the Plackett-Luce maximum-likelihood fit of every table's
winners (the probability that i wins a table is gamma_i / sum of the
table's gammas; with 2 players this is Bradley-Terry), on the Elo scale
(400 points = 10:1 odds), with the anchor fixed at 1000. The default anchor
is 20261031-083317, the oldest feed-forward run that still loads. Every run
refits the whole table, so older ratings move a little as results come in.
The table is written to elo/ratings.csv.
"""

import argparse
import csv
import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm

from train.compare import LATEST, checkpoint_network, resolve_checkpoint

ELO_DIR = Path("elo")
TABLES_PATH = ELO_DIR / "tables.csv"
RATINGS_PATH = ELO_DIR / "ratings.csv"
NETWORKS_PATH = ELO_DIR / "networks.txt"
DEFAULT_ANCHOR = "20261031-083317"
ANCHOR_ELO = 1000.0
ELO_SCALE = 400 / math.log(10)  # natural-log strength -> Elo points
SEATS = 4
# Virtual games added to each table, its wins split evenly among the
# players, so a network that never wins still gets a finite rating.
# Negligible next to G games per table.
PRIOR_GAMES = 1.0
TABLE_FIELDS = (
    ["focus", "rep", "games", "seed"]
    + [f"p{s}" for s in range(SEATS)]
    + [f"h{s}" for s in range(SEATS)]
    + [f"w{s}" for s in range(SEATS)]
)


@dataclass
class Entry:
    label: str
    path: Path
    network: str
    head: str
    hash: str


def label_for(path: Path) -> str:
    """"20261206-215919" for a run's latest actor, "20261205-222940/iter_900"
    for any other checkpoint file."""
    run = path.parent.name
    if path.name == LATEST:
        return run
    return f"{run}/{path.stem.removeprefix('actor_')}"


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def entry_for(path: Path) -> Entry:
    import torch

    network, _ = checkpoint_network(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    head = ckpt.get("actor_head", "-") if "state_dict" in ckpt else "-"
    return Entry(label_for(path), path, network, head, file_hash(path))


def read_list(path: Path) -> list[str]:
    """Non-empty lines of a list file, without # comments."""
    if not path.is_file():
        return []
    lines = (line.split("#", 1)[0].strip() for line in path.read_text().splitlines())
    return [line for line in lines if line]


def stable_int(*parts: object) -> int:
    """A 31-bit integer that depends only on `parts` (not on the process)."""
    digest = hashlib.sha256(":".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFF_FFFF


def fit_plackett_luce(
    tables: list[tuple[list[int], list[float]]],
    n: int,
    anchor: int,
    prior_games: float = PRIOR_GAMES,
) -> tuple[np.ndarray, np.ndarray]:
    """Elo ratings and their standard errors from tables of winners.

    Each table is (players, wins): distinct player indices and how many of
    the table's games each one won (every game has one winner). Each table
    gets `prior_games` extra games, their wins split evenly. Ratings are
    relative to `anchor` (fixed at ANCHOR_ELO, standard error 0). Raises
    ValueError if some players have no games linking them to the anchor."""
    tabs = []
    for players, wins in tables:
        w = np.asarray(wins, dtype=float) + prior_games / len(players)
        tabs.append((np.asarray(players), w, w.sum()))

    # Every player must be linked to the anchor through shared tables.
    links: list[set[int]] = [set() for _ in range(n)]
    for players, _, _ in tabs:
        for p in players:
            links[p].update(int(q) for q in players)
    seen, frontier = {anchor}, [anchor]
    while frontier:
        for j in links[frontier.pop()]:
            if j not in seen:
                seen.add(j)
                frontier.append(j)
    if len(seen) != n:
        raise ValueError("some networks have no games linking them to the anchor")

    # Minorization-maximization (Hunter 2004), on gamma = exp(strength).
    total_wins = np.zeros(n)
    for players, w, _ in tabs:
        np.add.at(total_wins, players, w)
    gamma = np.ones(n)
    for _ in range(10_000):
        denom = np.zeros(n)
        for players, _, games in tabs:
            np.add.at(denom, players, games / gamma[players].sum())
        new = total_wins / denom
        new /= new[anchor]
        done = np.max(np.abs(np.log(new) - np.log(gamma))) < 1e-10
        gamma = new
        if done:
            break

    # Standard errors from the observed Fisher information, anchor fixed:
    # each game at a table adds diag(p) - p p^T over its players.
    info = np.zeros((n, n))
    for players, _, games in tabs:
        p = gamma[players] / gamma[players].sum()
        info[np.ix_(players, players)] += games * (np.diag(p) - np.outer(p, p))
    keep = [i for i in range(n) if i != anchor]
    cov = np.linalg.inv(info[np.ix_(keep, keep)])
    se = np.zeros(n)
    se[keep] = np.sqrt(np.diag(cov))

    return ANCHOR_ELO + ELO_SCALE * np.log(gamma), ELO_SCALE * se


def play_tables(
    actors: list,
    tables: list[list[int]],
    games: int,
    seeds: list[int],
    pbar: tqdm | None = None,
) -> list[list[int]]:
    """Play `games` games at each table, all tables in one engine batch.

    `tables[t]` lists the 4 actor indices at table t. Game g of a table
    rotates the seating by g, so each actor plays every seat equally often.
    Each table's games use its own seed, so tables get different boards.
    Returns each table's wins per player, in the order of `tables[t]`.
    `pbar` is advanced by one as each table finishes."""
    import torch

    from catan_engine import Engine
    from train.ppo import DEVICE

    num_tables = len(tables)
    batch = num_tables * games
    # The engine seeds its whole batch from one number, so combine the
    # tables' seeds into one: the same tables reproduce the same games.
    engine = Engine(batch_size=batch, seed=stable_int(*seeds))

    # seat_actor[b, s]: index into `actors` of the network in seat s of game b.
    # seat_slot[b, s]: that network's position (0-3) in its table's list.
    game_idx = np.arange(batch)
    table_of = game_idx // games
    rotation = (game_idx % games) % SEATS
    seat_slot = (np.arange(SEATS)[None, :] + rotation[:, None]) % SEATS
    table_arr = np.asarray(tables)
    seat_actor = table_arr[table_of[:, None], seat_slot]

    wins = np.zeros((num_tables, SEATS), dtype=np.int64)
    done = np.zeros(batch, dtype=bool)  # first game in each slot is the one counted
    left = np.full(num_tables, games)

    with (
        torch.no_grad(),
        tqdm(
            total=batch,
            unit="game",
            desc=f"  games ({num_tables} tables x {games})",
            position=1,
            leave=False,
        ) as games_bar,
    ):
        while not done.all():
            states, players = engine.state()
            masks = engine.get_action_mask()
            actions = np.zeros(batch, dtype=np.int64)
            to_move = seat_actor[game_idx, players]
            for a in np.unique(to_move[~done]):
                idx = np.flatnonzero((to_move == a) & ~done)
                state = torch.as_tensor(states[idx]).float().to(DEVICE)
                logits = actors[a](state)
                mask = torch.as_tensor(masks[idx]).bool().to(DEVICE)
                logits[~mask] = -float("inf")
                actions[idx] = torch.argmax(logits, dim=-1).cpu().numpy()
            # Finished slots restart a new game; give them any legal move.
            for b in np.flatnonzero(done):
                actions[b] = np.flatnonzero(masks[b])[0]

            rewards, ended, _ = engine.step(actions.tolist())
            newly_done = np.flatnonzero(np.asarray(ended) & ~done)
            games_bar.update(len(newly_done))
            for b in newly_done:
                winner = int(np.argmax(rewards[b]))
                t = table_of[b]
                wins[t, seat_slot[b, winner]] += 1
                done[b] = True
                left[t] -= 1
                if left[t] == 0 and pbar is not None:
                    pbar.update(1)
    return wins.tolist()


def read_tables() -> list[dict]:
    if not TABLES_PATH.is_file():
        return []
    with TABLES_PATH.open(newline="") as f:
        return list(csv.DictReader(f))


def write_tables(rows: list[dict]) -> None:
    ELO_DIR.mkdir(exist_ok=True)
    rows = sorted(rows, key=lambda r: (r["focus"], int(r["rep"])))
    tmp = TABLES_PATH.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TABLE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(TABLES_PATH)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m train.elo")
    parser.add_argument(
        "--focus",
        metavar="LABEL",
        help="schedule tables only for this network and refit all ratings",
    )
    parser.add_argument(
        "--tables", type=int, default=100, help="tables per network as the focus"
    )
    parser.add_argument("--games", type=int, default=100, help="games per table")
    parser.add_argument(
        "--batch",
        type=int,
        default=50,
        help="tables played at once in one engine batch (memory vs speed)",
    )
    parser.add_argument(
        "--anchor",
        default=DEFAULT_ANCHOR,
        help=f"label of the network rated {ANCHOR_ELO:.0f} (default: {DEFAULT_ANCHOR})",
    )
    args = parser.parse_args()
    if args.games % SEATS:
        parser.error(f"--games must be a multiple of {SEATS} (seat rotation)")

    # Imported here so --help works without loading torch and the engine.
    from train.ppo import DEVICE, load_actor

    listed = read_list(NETWORKS_PATH)
    paths: list[Path] = []
    for name in listed:
        path = resolve_checkpoint(name)
        if path not in paths:
            paths.append(path)
    if len(paths) < SEATS:
        raise SystemExit(f"need at least {SEATS} networks in {NETWORKS_PATH}")
    entries = [entry_for(p) for p in paths]
    labels = [e.label for e in entries]
    index = {label: i for i, label in enumerate(labels)}
    if args.focus is not None and args.focus not in index:
        parser.error(f"focus {args.focus!r} is not in {NETWORKS_PATH}")
    focus_labels = [args.focus] if args.focus is not None else labels
    if args.anchor not in index:
        raise SystemExit(f"anchor {args.anchor!r} is not in {NETWORKS_PATH}")
    anchor = index[args.anchor]

    # Keep the stored tables. Use only those whose four checkpoints are all
    # listed, unchanged, and played with this many games; tables with a
    # changed checkpoint are dropped so they get replayed.
    current = {e.label: e.hash for e in entries}
    rows, valid = [], []
    for r in read_tables():
        players = [r[f"p{s}"] for s in range(SEATS)]
        hashes = [r[f"h{s}"] for s in range(SEATS)]
        if any(p in current and current[p] != h for p, h in zip(players, hashes)):
            continue
        rows.append(r)
        if all(p in current for p in players) and int(r["games"]) == args.games:
            valid.append(r)
    have = {(r["focus"], int(r["rep"])) for r in valid}

    # Only restrict the focus. Keep opponent selection identical to a full run.
    todo = []
    for focus in focus_labels:
        opponents = [label for label in labels if label != focus]
        for rep in range(args.tables):
            if (focus, rep) in have:
                continue
            rng = random.Random(stable_int("opponents", focus, rep))
            others = rng.sample(opponents, SEATS - 1)
            todo.append((focus, rep, [focus] + others))
    print(
        f"anchor ({ANCHOR_ELO:.0f}): {args.anchor}\n"
        f"focus: {args.focus or 'all'} ({len(entries)} networks in pool)\n"
        f"{len(focus_labels)} x {args.tables} tables x {args.games} games; "
        f"{len(focus_labels) * args.tables - len(todo)} tables already played, "
        f"{len(todo)} to play\n"
    )

    if todo:
        print(f"loading {len(paths)} networks from {NETWORKS_PATH}")
        actors = [load_actor(p, DEVICE) for p in paths]
    with tqdm(
        total=len(todo), unit="table", desc="tables", smoothing=0.05, position=0
    ) as pbar:
        for start in range(0, len(todo), args.batch):
            chunk = todo[start : start + args.batch]
            seeds = [stable_int("seed", focus, rep) for focus, rep, _ in chunk]
            results = play_tables(
                actors,
                [[index[p] for p in players] for _, _, players in chunk],
                args.games,
                seeds,
                pbar,
            )
            for (focus, rep, players), seed, wins in zip(chunk, seeds, results):
                row = {"focus": focus, "rep": rep, "games": args.games, "seed": seed}
                for s in range(SEATS):
                    row[f"p{s}"] = players[s]
                    row[f"h{s}"] = current[players[s]]
                    row[f"w{s}"] = wins[s]
                rows.append(row)
                valid.append(row)
            # Save after every batch, so an interrupted run keeps what it played.
            write_tables(rows)
            pbar.set_postfix_str(f"last: {chunk[-1][0]}")
    if not todo:
        write_tables(rows)

    tables = [
        (
            [index[r[f"p{s}"]] for s in range(SEATS)],
            [int(r[f"w{s}"]) for s in range(SEATS)],
        )
        for r in valid
    ]
    elo, se = fit_plackett_luce(tables, len(entries), anchor)

    games_played = np.zeros(len(entries), dtype=np.int64)
    for players, wins in tables:
        games_played[players] += args.games

    order = np.argsort(-elo)
    out = []
    print(f"{'#':>3}  {'elo':>6}  {'± 95%':>6}  {'games':>7}  {'network':<34} type")
    for rank, i in enumerate(order, 1):
        e = entries[i]
        kind = e.network if e.head == "-" else f"{e.network}/{e.head}"
        print(
            f"{rank:>3}  {elo[i]:6.0f}  {1.96 * se[i]:6.0f}  {games_played[i]:7d}"
            f"  {e.label:<34} {kind}"
        )
        out.append(
            {
                "rank": rank,
                "elo": round(elo[i], 1),
                "ci95": round(1.96 * se[i], 1),
                "games": int(games_played[i]),
                "network": e.label,
                "type": kind,
                "path": str(e.path),
            }
        )
    with RATINGS_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    print(f"\n± is relative to the anchor. Ratings written to {RATINGS_PATH}")


if __name__ == "__main__":
    main()
