"""Small helpers for resolving NBA player and team names."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from nba_api.stats.static import players, teams


TEAM_ABBREVIATION_ALIASES = {
    "GS": "GSW",
    "NO": "NOP",
    "NY": "NYK",
    "SA": "SAS",
    "UTAH": "UTA",
    "PHO": "PHX",
}


def normalize_name(value: str) -> str:
    ascii_value = (
        unicodedata.normalize("NFKD", value)
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    return re.sub(r"[^a-z0-9]+", " ", ascii_value.lower()).strip()


def get_player_name_map() -> dict[int, str]:
    return {int(player["id"]): player["full_name"] for player in players.get_players()}


def get_team_id_to_abbreviation_map() -> dict[int, str]:
    return {int(team["id"]): team["abbreviation"] for team in teams.get_teams()}


def get_team_name_to_abbreviation_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for team in teams.get_teams():
        abbreviation = team["abbreviation"]
        values = [
            team["full_name"],
            team["nickname"],
            team["city"],
            f"{team['city']} {team['nickname']}",
        ]
        for value in values:
            mapping[normalize_name(value)] = abbreviation
    return mapping


def resolve_player(player_name: str) -> dict[str, Any]:
    query = normalize_name(player_name)
    all_players = players.get_players()

    exact_matches = [
        player
        for player in all_players
        if normalize_name(player["full_name"]) == query
    ]
    if exact_matches:
        return exact_matches[0]

    partial_matches = [
        player
        for player in all_players
        if query in normalize_name(player["full_name"])
    ]
    if not partial_matches:
        raise ValueError(f"No NBA player found for '{player_name}'.")
    if len(partial_matches) > 1:
        names = ", ".join(player["full_name"] for player in partial_matches[:5])
        raise ValueError(f"Player name '{player_name}' is ambiguous. Matches: {names}")
    return partial_matches[0]


def resolve_team_abbreviation(team_name: str) -> str:
    raw = team_name.strip()
    upper = raw.upper()
    if upper in TEAM_ABBREVIATION_ALIASES:
        return TEAM_ABBREVIATION_ALIASES[upper]

    all_teams = teams.get_teams()
    abbreviations = {team["abbreviation"] for team in all_teams}
    if upper in abbreviations:
        return upper

    query = normalize_name(raw)
    for team in all_teams:
        values = [
            team["full_name"],
            team["nickname"],
            team["city"],
            f"{team['city']} {team['nickname']}",
        ]
        if any(normalize_name(value) == query for value in values):
            return team["abbreviation"]

    for team in all_teams:
        if query in normalize_name(team["full_name"]) or query in normalize_name(team["nickname"]):
            return team["abbreviation"]

    raise ValueError(f"No NBA team found for opponent '{team_name}'.")


def team_display_name(team_abbreviation: str) -> str:
    for team in teams.get_teams():
        if team["abbreviation"] == team_abbreviation:
            return team["nickname"]
    return team_abbreviation
