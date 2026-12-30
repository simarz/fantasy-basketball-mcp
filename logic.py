"""Schedule, lineup and projection math. No ESPN calls, so it's unit tested."""
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from datetime import datetime, timedelta
from math import erf, sqrt
from statistics import stdev

RECENT_WEIGHT = 0.6  # roles change fast, so recent form outweighs the season average
REPLACEMENT_RANK = 10  # wire depth you can count on: the top few free agents get claimed fast
DEFAULT_CV = 0.35  # typical game-to-game spread of NBA fantasy points as a share of avg, for players with few games
GAME_LENGTH = timedelta(hours=2.5)  # tip-off to final buzzer, roughly
MIN_GAIN = 0.05  # expected points a move must add; less than this shows as 0.0

# A player in the lineup math: (avg fantasy points per game, scoring-period days with a game left, slots he can fill).
Line = tuple[float, list[int], Collection[str]]


def counts(player) -> bool:
    """OUT and IR players are skipped. DTD still counts (the output flags it)."""
    return player.injuryStatus != "OUT" and player.lineupSlot != "IR"


def form_avg(player) -> float:
    """60% last-15-days avg + 40% season avg. Season avg alone if no recent games."""
    recent = player.stats.get(f"{player.year}_last_15", {}).get("applied_avg", 0)
    if not recent:
        return round(player.avg_points, 1)
    return round(RECENT_WEIGHT * recent + (1 - RECENT_WEIGHT) * player.avg_points, 1)


def long_term(player) -> float:
    """Rest-of-season value: the better of season avg and ESPN's projection (which prices in role and usage),
    so a slump or a ramp-up after injury doesn't make a key player look droppable."""
    return round(max(player.avg_points, player.projected_avg_points or 0), 1)


def replacement_level(free_agents) -> float:
    """Long-term value you can reliably get back off the wire: the REPLACEMENT_RANK-th best available free agent."""
    values = sorted((long_term(p) for p in free_agents), reverse=True)
    return values[min(REPLACEMENT_RANK, len(values)) - 1] if values else 0.0


def keepers(roster, replacement: float, keep=()) -> set[str]:
    """Names never suggested as drops: top 6 by long-term value, anyone above replacement level
    (you couldn't get that value back off the wire), and anyone named in `keep`."""
    top6 = {p.name for p in sorted(roster, key=long_term, reverse=True)[:6]}
    return top6 | {p.name for p in roster if long_term(p) > replacement} | set(keep)


def playing_per_day(games_by_player: dict[str, list[int]]) -> Counter:
    return Counter(d for days in games_by_player.values() for d in days)


def best_lineup(players: list[tuple[float, Collection[str]]], slots: Sequence[str]) -> list[int]:
    """Indices of the players who start: highest avg first, each kept if everyone so far still fits a slot.

    Valid lineups form a matroid, so this greedy is optimal; the fit check is an augmenting path (Kuhn's algorithm).
    """
    owner: dict[int, int] = {}  # slot index -> player index

    def place(i: int, seen: set[int]) -> bool:
        for s, slot in enumerate(slots):
            if slot in players[i][1] and s not in seen:
                seen.add(s)
                if s not in owner or place(owner[s], seen):
                    owner[s] = i
                    return True
        return False

    for i in sorted(range(len(players)), key=lambda i: -players[i][0]):
        place(i, set())
    return sorted(owner.values())


def roster_strength(roster, slots: Sequence[str]) -> float:
    """Points the best healthy lineup scores, by long-term value, on a day everyone plays.

    Says who is strong now, after the trades and injuries that season points lag behind.
    """
    players = [(long_term(p), p.eligibleSlots) for p in roster if counts(p)]
    return round(sum(players[i][0] for i in best_lineup(players, slots)), 1)


def all_play(weekly_scores: dict[str, list[float]]) -> dict[str, tuple[int, int, int]]:
    """(wins, losses, ties) per team if it had played every other team every week.

    A record well above its all-play record is luck with opponents, not strength. Only weeks every team has played count.
    """
    weeks = min(map(len, weekly_scores.values()), default=0)
    out = {}
    for team, scores in weekly_scores.items():
        others = [s for t, s in weekly_scores.items() if t != team]
        pairs = [(scores[w], o[w]) for w in range(weeks) for o in others]
        out[team] = (sum(a > b for a, b in pairs), sum(a < b for a, b in pairs), sum(a == b for a, b in pairs))
    return out


def open_slots(slots: Sequence[str], taken: Sequence[str]) -> list[str]:
    """`slots` minus the ones already used."""
    left = list(slots)
    for slot in taken:
        if slot in left:
            left.remove(slot)
    return left


def live_share(tip: datetime, now: datetime) -> float:
    """Share of a game still to be played, by the clock: 1 before tip-off, 0 once it should be over."""
    return min(max(1 - (now - tip) / GAME_LENGTH, 0.0), 1.0)


def starts(lines: list[Line], slots: Sequence[str], taken: Mapping[int, Sequence[str]] = {}) -> list[int]:
    """Line index for every game left that starts (one entry per player-game): each day, the best lineup by avg.

    `taken` is slots per day that are locked by players whose game already tipped off.
    """
    by_day = defaultdict(list)
    for i, (_, days, _) in enumerate(lines):
        for d in days:
            by_day[d].append(i)
    return [
        ids[j] for d, ids in by_day.items()
        for j in best_lineup([(lines[i][0], lines[i][2]) for i in ids], open_slots(slots, taken.get(d, ())))
    ]


def effective_games(lines, slots: Sequence[str]) -> int:
    """Games that can score: each day, only as many players as fit the starting slots by position."""
    return len(starts(list(lines), slots))


def game_sd(log: list[float], avg: float) -> float:
    """Game-to-game std dev of a player's fantasy points: his last 20 games, or DEFAULT_CV x avg with under 5."""
    recent = log[-20:]
    return stdev(recent) if len(recent) >= 5 else DEFAULT_CV * avg


def win_probability(margin: float, variance: float) -> float:
    """P(final margin > 0) for a margin ~ Normal(margin, variance). A week sums many games, so normal is close."""
    if variance <= 0:
        return 0.5 if margin == 0 else float(margin > 0)
    return 0.5 * (1 + erf(margin / sqrt(2 * variance)))


def best_swaps(
    roster: Mapping, drops: Collection, pickups: Mapping, max_adds: int, slots: Sequence[str], days: Sequence[int],
    open_spots: int = 0, locked: Collection = (), taken: Mapping[int, Sequence[str]] = {},
) -> list[dict]:
    """Greedy: make the move (who to add, when, and who to drop for him) that adds the most expected points, repeat
    while it still helps. Returned in that order, so the first n moves are the plan for n adds.

    `roster` and `pickups` map a player key to his Line; `days` is every day left. Each roster spot is a timeline of
    holders: a move on day D ends one holder's stay and starts the pickup's, so a pickup can stream into a spot for
    two days and then make way for the next one. `open_spots` are empty, so filling them drops nobody (drop is None).
    `drops` holds every key that may be dropped, pickups included. `locked` players' games today have tipped off, so
    they can't be dropped until the next day.

    Only games on days with an open slot the pickup can fill (or beating that day's weakest starter) add value,
    so open slots on light nights rank pickups higher on their own. Each move's `lines` is the roster after it and
    the moves before it, with every player's days cut to his stay.
    """
    pool = {**roster, **pickups}
    slots_on = {t: open_slots(slots, taken.get(t, ())) for t in days}
    # Each spot is [(holder, first day), ...]; a stay ends when the next one starts. Open spots go first to win ties.
    spots = [[(None, days[0])] for _ in range(open_spots)] + [[(k, days[0])] for k in roster]

    def lineup(t: int, keys) -> tuple[float, int]:
        """(expected points, starters) on day t if these players are on the roster."""
        playing = [pool[k] for k in keys if t in pool[k][1]]
        started = best_lineup([(avg, fits) for avg, _, fits in playing], slots_on[t])
        return sum(playing[i][0] for i in started), len(started)

    def stays():
        """(spot, index in it, holder, first day, day after the last) for every stay."""
        for spot in spots:
            ends = [start for _, start in spot[1:]] + [days[-1] + 1]
            for i, ((k, start), end) in enumerate(zip(spot, ends)):
                yield spot, i, k, start, end

    def rostered(t: int) -> list:
        return [k for _, _, k, start, end in stays() if k is not None and start <= t < end]

    moves, used = [], set()
    for _ in range(max_adds):
        held = {t: rostered(t) for t in days}
        base = {t: lineup(t, held[t]) for t in days}
        best, best_gain = None, MIN_GAIN
        for spot, i, k, start, end in stays():
            if k is not None and k not in drops:
                continue
            # A pickup stays at least a day.
            window = [t for t in days if start + (i > 0 or k in locked) <= t < end]
            rest = {t: [h for h in held[t] if h != k] for t in window}
            without = {t: lineup(t, rest[t])[0] for t in window}
            for p, (_, games, _) in pickups.items():
                if p in used or (i + 1 < len(spot) and p not in drops):  # he'd have to be dropped for the next one
                    continue
                gain = 0.0
                for t in reversed(window):  # latest day first, so ties hold the current player as long as possible
                    gain += (lineup(t, [*rest[t], p])[0] if t in games else without[t]) - base[t][0]
                    if gain > best_gain + 1e-9:
                        best, best_gain = (spot, i, p, t), gain
        if best is None:
            break
        spot, i, p, day = best
        spot.insert(i + 1, (p, day))
        used.add(p)
        net_games = sum(lineup(t, rostered(t))[1] - base[t][1] for t in days)
        lines = {
            k: (pool[k][0], [t for t in pool[k][1] if start <= t < end], pool[k][2])
            for _, _, k, start, end in stays() if k is not None
        }
        moves.append({"day": day, "pickup": p, "net_games": net_games, "expected_gain": round(best_gain, 1), "lines": lines})
    # Set last: a later move can slip in ahead of an earlier one, which then drops that pickup instead.
    dropped = {p: spot[i][0] for spot in spots for i, (p, _) in enumerate(spot[1:])}
    return [{"drop": dropped[m["pickup"]], **m} for m in moves]
