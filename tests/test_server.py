"""Tools run against a fake league: no ESPN calls."""
import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import server

TODAY, TOMORROW = 10, 11
SLOTS = {"0": 1, "11": 1, "12": 2, "13": 1}  # ESPN slot ids: PG, UT, BE x2, IR


def player(id, avg, slot="", tips=None, injury="ACTIVE", fits=("PG", "UT")):
    """`tips` maps a day to hours from now until tip-off (negative: already started)."""
    now = datetime.now()
    return SimpleNamespace(
        playerId=id, name=f"p{id}", year=2027, avg_points=avg, projected_avg_points=0, stats={}, injuryStatus=injury,
        lineupSlot=slot, eligibleSlots=list(fits), on_waivers=False,
        schedule={str(d): {"team": "X", "date": now + timedelta(hours=h)} for d, h in (tips or {}).items()},
    )


class TestTools(unittest.TestCase):
    def run_tool(self, tool, mine, theirs=(), wire=(), adds=None, first_tip=1, lock="FIRSTGAME_SCORINGPERIOD", **kwargs):
        """`first_tip` is hours from now until the first NBA game of TODAY."""
        tip = (datetime.now() + timedelta(hours=first_tip)).timestamp() * 1000
        roster_settings = {"lineupSlotCounts": SLOTS, "rosterLocktimeType": lock}
        league = Mock(pro_schedule={1: {str(TODAY): [{"date": tip}]}})
        league.espn_request.league_get.return_value = {"settings": {"rosterSettings": roster_settings}}
        me = SimpleNamespace(team_id=1, team_name="Me", roster=list(mine))
        opp = SimpleNamespace(team_id=2, team_name="Opp", roster=list(theirs))
        box = SimpleNamespace(home_team=me, away_team=opp, home_score=100, away_score=100)
        fakes = dict(
            load_league=lambda: league, my_team=lambda lg: me, my_matchup=lambda lg, t: (box, opp),
            days_left=lambda lg: [TODAY, TOMORROW], starter_slots=lambda lg: ("PG", "UT"), game_logs=lambda lg, ids: {},
            day_label=lambda lg, d: f"day {d}", adds_left=lambda *a: adds, free_agents=lambda lg: list(wire),
        )
        with patch.multiple(server, **fakes):
            return tool(**kwargs)

    def test_live_game_adds_what_is_left_of_it(self):
        out = self.run_tool(server.predict_matchup, [
            player(1, 40, "PG", {TODAY: -1.25}),  # halfway through: 20 to come
            player(2, 30, "BE", {TODAY: -1.25}),  # live, but on the bench
            player(3, 30, "UT", {TODAY: -5}),  # finished
        ])
        self.assertAlmostEqual(out["my_points_left"], 20, delta=0.1)
        self.assertGreater(out["win_probability"], 0.5)

    def test_locked_starters_use_up_tonights_slots(self):
        out = self.run_tool(server.predict_matchup, [
            player(1, 40, "PG", {TODAY: -5}),
            player(2, 30, "UT", {TODAY: 1}),
            player(3, 20, "BE", {TODAY: 1}),  # the PG slot is gone, so he sits
        ])
        self.assertEqual(out["my_points_left"], 30)

    def test_streams_fill_open_spot_first(self):
        mine = [player(1, 40, "PG", {TODAY: 1}), player(2, 30, "UT")]
        out = self.run_tool(server.suggest_streams, mine, wire=[player(9, 20, tips={TODAY: 1, TOMORROW: 25})])
        self.assertEqual(out["open_spots"], 2)
        [move] = out["moves"]
        self.assertEqual((move["day"], move["drop"], move["pickup"]), ("day 10", None, "p9"))
        self.assertEqual(move["pickup_days"], ["day 10", "day 11"])

    def test_adds_after_the_first_tip_count_from_tomorrow(self):
        # An empty spot and two free agents who play later tonight; only p9 plays tomorrow too.
        wire = [player(8, 40, tips={TODAY: 1}), player(9, 20, tips={TODAY: 1, TOMORROW: 25})]
        picks = lambda **kw: [
            (m["day"], m["pickup"], m["pickup_days"])
            for m in self.run_tool(server.suggest_streams, [player(1, 40, "PG")], wire=wire, **kw)["moves"]
        ]
        tonight = [("day 10", "p8", ["day 10"]), ("day 10", "p9", ["day 10", "day 11"])]
        self.assertEqual(picks(first_tip=1), tonight)
        self.assertEqual(picks(first_tip=-1), [("day 11", "p9", ["day 11"])])
        self.assertEqual(picks(first_tip=-1, lock="INDIVIDUAL_GAME"), tonight)

    def test_chained_streams_and_win_probability(self):
        stars = [player(i, 50, "IR" if i > 3 else "BE") for i in range(1, 7)]  # no games, fill the top 6
        mine = [*stars, player(7, 5, "PG")]
        # 10 better free agents without games keep the two streamers at or below replacement level.
        wire = [player(i, 30) for i in range(20, 30)] + [player(8, 20, tips={TODAY: 1}), player(9, 25, tips={TOMORROW: 25})]
        out = self.run_tool(server.suggest_streams, mine, wire=wire)
        self.assertEqual(
            [(m["day"], m["drop"], m["pickup"]) for m in out["moves"]], [("day 11", "p8", "p9"), ("day 10", "p7", "p8")])
        self.assertEqual([m["pickup_days"] for m in out["moves"]], [["day 11"], ["day 10"]])
        first, both = [m["win_probability_after"] for m in out["moves"]]
        self.assertGreater(first, 0.5)
        self.assertGreaterEqual(both, first)
        # Naming the streamer in `keep` stops the chain.
        kept = self.run_tool(server.suggest_streams, mine, wire=wire, keep=["p8"])
        self.assertEqual([(m["drop"], m["pickup"]) for m in kept["moves"]], [("p7", "p9")])
        self.assertEqual(len(self.run_tool(server.suggest_streams, mine, wire=wire, adds=1)["moves"]), 1)


if __name__ == "__main__":
    unittest.main()
