#!/usr/bin/env python3
"""Импорт плейлиста Spotify из CSV в Яндекс Музыку.

Читает выгрузку вида Exportify / «My Spotify Library.csv», ищет каждый трек
в каталоге Яндекса и собирает плейлист. Старый метод /import/playlist больше
не работает, поэтому поиск и запись идут через неофициальный API.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable, Optional

from yandex_music import Client, Track
from yandex_music.exceptions import (
    NetworkError,
    TimedOutError,
    UnauthorizedError,
    YandexMusicError,
)
from yandex_music.utils.difference import Difference
from yandex_music.utils.request import Request

ROOT = Path(__file__).resolve().parent
DEFAULT_CSV = ROOT / "tmp" / "My Spotify Library.csv"
PROGRESS_PATH = ROOT / "tmp" / "import-progress.jsonl"
STATE_PATH = ROOT / "tmp" / "import-state.json"
MATCHED_PATH = ROOT / "tmp" / "matched.csv"
MISSING_PATH = ROOT / "tmp" / "missing.csv"
REVIEW_PATH = ROOT / "tmp" / "review.csv"

TOKEN_ENV_NAMES = ("YANDEX_MUSIC_TOKEN", "YANDEX_TOKEN")
TOKEN_FILE_KEYS = ("YANDEX_MUSIC_TOKEN", "YANDEX_TOKEN")
PROXY_ENV_NAMES = ("YANDEX_MUSIC_PROXY", "HTTPS_PROXY", "https_proxy")
GEO_BLOCK_MARKERS = ("451", "Unavailable For Legal Reasons")

DEFAULT_TIMEOUT = 30.0
DEFAULT_DELAY = 0.35
DEFAULT_LIMIT = None
DEFAULT_PLAYLIST_NAME = None
DEFAULT_PROXY = None
DEFAULT_TOKEN = None
DEFAULT_DRY_RUN = False
DEFAULT_RESET = False
DEFAULT_ACCEPT_REVIEW = False
DEFAULT_ACCEPT_AMBIGUOUS = False
DEFAULT_LOGIN = False
DEFAULT_PLAYLIST_FALLBACK = "Импорт из Spotify"
DEFAULT_PLAYLIST_VISIBILITY = "private"
DEFAULT_RETRY_ATTEMPTS = 4
DEFAULT_RETRY_DELAY = 2.0
INSERT_BATCH = 80
INSERT_PAUSE = 0.4
SEARCH_PAGE_SIZE_HINT = 10
REPORT_EVERY = 25

FEAT_RE = re.compile(
    r"\s*[\(\[]\s*(feat\.?|ft\.?|featuring|with)\b.*?[\)\]]",
    re.IGNORECASE,
)
TRAILING_BRACKETS_RE = re.compile(r"\s*\[[^\[\]]*\]\s*$")
NON_ALNUM_RE = re.compile(r"[^0-9a-zа-яё]+", re.IGNORECASE)
SPACE_RE = re.compile(r"\s+")
CYR_TO_LAT = {
    "а": "a",
    "б": "b",
    "в": "v",
    "г": "g",
    "д": "d",
    "е": "e",
    "ё": "e",
    "ж": "zh",
    "з": "z",
    "и": "i",
    "й": "y",
    "к": "k",
    "л": "l",
    "м": "m",
    "н": "n",
    "о": "o",
    "п": "p",
    "р": "r",
    "с": "s",
    "т": "t",
    "у": "u",
    "ф": "f",
    "х": "kh",
    "ц": "ts",
    "ч": "ch",
    "ш": "sh",
    "щ": "sch",
    "ъ": "",
    "ы": "y",
    "ь": "",
    "э": "e",
    "ю": "yu",
    "я": "ya",
}
LATIN_FOLDS = (
    ("sch", "sh"),
    ("kh", "h"),
    ("yo", "e"),
    ("yu", "u"),
    ("ya", "a"),
    ("ts", "c"),
)


@dataclass(frozen=True)
class SourceTrack:
    index: int
    title: str
    artist: str
    album: str
    playlist: str
    isrc: str
    spotify_id: str


@dataclass
class MatchResult:
    status: str
    track: Optional[Track] = None
    score: float = 0.0
    reason: str = ""
    candidate_label: str = ""


def normalize(value: str) -> str:
    text = unicodedata.normalize("NFKC", value or "")
    text = text.replace("ё", "е").replace("Ё", "Е")
    text = text.casefold()
    text = NON_ALNUM_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def to_latin(value: str) -> str:
    text = unicodedata.normalize("NFKC", value or "").casefold().replace("ё", "е")
    return "".join(CYR_TO_LAT.get(char, char) for char in text)


def fold_latin(value: str) -> str:
    text = normalize(to_latin(value))
    for source, target in LATIN_FOLDS:
        text = text.replace(source, target)
    return text


def text_forms(value: str) -> list[str]:
    forms = []
    for item in (normalize(value), normalize(to_latin(value)), fold_latin(value)):
        if item and item not in forms:
            forms.append(item)
    return forms


def strip_feat(value: str) -> str:
    return SPACE_RE.sub(" ", FEAT_RE.sub(" ", value or "")).strip()


def strip_trailing_brackets(value: str) -> str:
    text = (value or "").strip()
    while True:
        updated = TRAILING_BRACKETS_RE.sub("", text).strip()
        if not updated or updated == text:
            return text
        text = updated


def title_variants(value: str) -> list[str]:
    variants = []
    for item in (
        value,
        strip_feat(value),
        strip_trailing_brackets(value),
        strip_trailing_brackets(strip_feat(value)),
        strip_feat(strip_trailing_brackets(value)),
    ):
        text = (item or "").strip()
        if text and text not in variants:
            variants.append(text)
    return variants


def similarity(left: str, right: str) -> float:
    left_forms = text_forms(left)
    right_forms = text_forms(right)
    if not left_forms or not right_forms:
        return 0.0
    best = 0.0
    for a in left_forms:
        for b in right_forms:
            if a == b:
                return 1.0
            best = max(best, SequenceMatcher(None, a, b).ratio())
    return best


def title_similarity(source_title: str, track: Track) -> float:
    titles = [track.title or ""]
    if track.version:
        titles.append(f"{track.title} {track.version}")
        titles.append(f"{track.title} ({track.version})")
    best = 0.0
    for source in title_variants(source_title):
        for title in titles:
            for candidate in title_variants(title):
                best = max(best, similarity(source, candidate))
    return best


def artist_similarity(source_artist: str, yandex_artists: Iterable[str]) -> float:
    names = [name for name in yandex_artists if name]
    if not names:
        return 0.0
    source_forms = text_forms(source_artist)
    joined = ", ".join(names)
    best = similarity(source_artist, joined)
    for name in names:
        best = max(best, similarity(source_artist, name))
        for source in source_forms:
            for current in text_forms(name):
                if current in source or source in current:
                    best = max(best, 0.96)
    for source in source_forms:
        for current in text_forms(joined):
            if current in source or source in current:
                best = max(best, 0.94)
    return best


def album_similarity(source_album: str, track: Track) -> float:
    if not source_album or not track.albums:
        return 0.0
    return max(similarity(source_album, album.title or "") for album in track.albums)


def track_label(track: Track) -> str:
    artists = ", ".join(track.artists_name() or [])
    title = track.title or str(track.id)
    if track.version and track.version.lower() not in title.lower():
        title = f"{title} ({track.version})"
    return f"{artists} - {title}" if artists else title


def track_ref(track: Track) -> Optional[str]:
    if not track.albums or track.albums[0].id is None or track.id is None:
        return None
    return f"{track.id}:{track.albums[0].id}"


def score_candidate(source: SourceTrack, track: Track) -> tuple[float, str]:
    if source.isrc and track.isrc and source.isrc.casefold() == str(track.isrc).casefold():
        return 1.0, "isrc"
    title_score = title_similarity(source.title, track)
    artist_score = artist_similarity(source.artist, track.artists_name() or [])
    album_score = album_similarity(source.album, track)
    score = (title_score * 0.62) + (artist_score * 0.30) + (album_score * 0.08)
    if track.available is False:
        score -= 0.03
    if title_score >= 0.92 and artist_score >= 0.78:
        return score, "title+artist"
    if title_score >= 0.84 and artist_score >= 0.90 and album_score >= 0.72:
        return score, "title+artist+album"
    if title_score >= 0.97 and artist_score >= 0.60:
        return score, "exact-title"
    return score, "weak"


def is_confident(score: float, reason: str) -> bool:
    if reason == "isrc":
        return True
    if reason in {"title+artist", "title+artist+album", "exact-title"} and score >= 0.84:
        return True
    return False


def load_tracks(path: Path) -> list[SourceTrack]:
    if not path.is_file():
        raise SystemExit(f"CSV не найден: {path}")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise SystemExit(f"В CSV нет заголовка: {path}")
        fields = {name.strip(): name for name in reader.fieldnames if name}
        required = ("Track name", "Artist name")
        missing = [name for name in required if name not in fields]
        if missing:
            raise SystemExit(
                "Ожидались колонки Exportify: Track name, Artist name, Album, "
                f"Playlist name, ISRC, Spotify - id. Нет: {', '.join(missing)}"
            )

        def cell(row: dict, column: str) -> str:
            key = fields.get(column)
            if not key:
                return ""
            return (row.get(key) or "").strip()

        tracks: list[SourceTrack] = []
        for index, row in enumerate(reader, start=1):
            title = cell(row, "Track name")
            artist = cell(row, "Artist name")
            if not title or not artist:
                continue
            tracks.append(
                SourceTrack(
                    index=index,
                    title=title,
                    artist=artist,
                    album=cell(row, "Album"),
                    playlist=cell(row, "Playlist name"),
                    isrc=cell(row, "ISRC"),
                    spotify_id=cell(row, "Spotify - id") or f"row-{index}",
                )
            )
    if not tracks:
        raise SystemExit(f"В CSV нет треков: {path}")
    return tracks


def load_token_from_files() -> str:
    for name in (".env", "token.txt"):
        path = ROOT / name
        if not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            upper = line.upper()
            for key in TOKEN_FILE_KEYS:
                prefix = f"{key}="
                if upper.startswith(prefix):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
            if name == "token.txt":
                return line
    return ""


def env_token() -> str:
    for name in TOKEN_ENV_NAMES:
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    return ""


def resolve_proxy(cli_proxy: Optional[str]) -> Optional[str]:
    if cli_proxy and cli_proxy.strip():
        return cli_proxy.strip()
    for name in PROXY_ENV_NAMES:
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    return None


def is_geo_block(exc: BaseException) -> bool:
    text = str(exc)
    return any(marker in text for marker in GEO_BLOCK_MARKERS)


def geo_block_exit() -> None:
    raise SystemExit(
        "Яндекс Музыка ответила 451: сервис недоступен с этого IP.\n"
        "Запускайте скрипт из России или СНГ либо передайте прокси:\n"
        "  --proxy http://host:port\n"
        "Прокси также можно задать через YANDEX_MUSIC_PROXY или HTTPS_PROXY."
    )


def save_token(token: str) -> Path:
    path = ROOT / "token.txt"
    path.write_text(token.strip() + "\n", encoding="utf-8")
    path.chmod(0o600)
    return path


def login_and_save_token(timeout: float, proxy: Optional[str]) -> str:
    client = Client(request=Request(timeout=timeout, proxy_url=proxy))

    def on_code(code) -> None:
        print("Откройте ссылку и подтвердите вход:")
        print(f"  {code.verification_url}")
        print(f"Код: {code.user_code}")

    print("Запрашиваю код входа в Яндекс...")
    try:
        oauth = client.device_auth(on_code=on_code)
    except YandexMusicError as exc:
        if is_geo_block(exc):
            geo_block_exit()
        raise
    token = (oauth.access_token or "").strip()
    if not token:
        raise SystemExit("Яндекс не вернул токен.")
    path = save_token(token)
    print(f"Токен сохранён в {path}")
    return token


def resolve_token(cli_token: Optional[str], login: bool, timeout: float, proxy: Optional[str], required: bool) -> str:
    token = (cli_token or env_token() or load_token_from_files() or "").strip()
    if token:
        return token
    if login:
        return login_and_save_token(timeout, proxy)
    if required:
        raise SystemExit(
            "Нет токена Яндекс Музыки.\n"
            "Как получить:\n"
            "  1. python main.py --login\n"
            "     или откройте https://oauth.yandex.ru/authorize?response_type=token"
            "&client_id=23cabbbdc6cd418abb4b39c32c41195d\n"
            "  2. Скопируйте access_token из адреса после входа.\n"
            "Передайте его через --token, переменную YANDEX_MUSIC_TOKEN "
            "или файл .env / token.txt."
        )
    return ""


def build_client(token: str, timeout: float, proxy: Optional[str]) -> Client:
    request = Request(timeout=timeout, proxy_url=proxy)
    client = Client(token, request=request) if token else Client(request=request)
    try:
        client.init()
    except YandexMusicError as exc:
        if is_geo_block(exc):
            geo_block_exit()
        raise
    account = getattr(getattr(client, "me", None), "account", None)
    if account is not None and getattr(account, "service_available", True) is False:
        print("Яндекс Музыка пометила сервис как недоступный для этого IP.")
        if not proxy:
            print("Если дальше будет ошибка 451, запустите скрипт из России/СНГ или укажите --proxy.")
    return client


def call_with_retries(action, *, attempts: int = DEFAULT_RETRY_ATTEMPTS, delay: float = DEFAULT_RETRY_DELAY):
    last_error: Optional[BaseException] = None
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except UnauthorizedError:
            raise
        except (TimedOutError, NetworkError, YandexMusicError) as exc:
            last_error = exc
            if is_geo_block(exc):
                geo_block_exit()
            if attempt == attempts:
                break
            wait = delay * attempt
            print(f"  повтор {attempt}/{attempts - 1} через {wait:.1f} с: {exc}")
            time.sleep(wait)
    assert last_error is not None
    raise last_error


def search_tracks(client: Client, query: str) -> list[Track]:
    if not query.strip():
        return []
    result = call_with_retries(lambda: client.search(query, type_="track"))
    if result is None or result.tracks is None or not result.tracks.results:
        return []
    return list(result.tracks.results[:SEARCH_PAGE_SIZE_HINT])


def pick_match(source: SourceTrack, candidates: list[Track], accept_ambiguous: bool = False) -> MatchResult:
    ranked: list[tuple[float, str, Track]] = []
    seen: set[str] = set()
    for track in candidates:
        ref = track_ref(track) or str(track.id)
        if ref in seen:
            continue
        seen.add(ref)
        score, reason = score_candidate(source, track)
        ranked.append((score, reason, track))
    if not ranked:
        return MatchResult(status="missing", reason="no-results")
    ranked.sort(key=lambda item: item[0], reverse=True)
    best_score, best_reason, best_track = ranked[0]
    label = track_label(best_track)
    if is_confident(best_score, best_reason):
        if len(ranked) > 1:
            second_score, second_reason, second_track = ranked[1]
            close = best_score - second_score < 0.04
            different = (track_ref(best_track) or best_track.id) != (track_ref(second_track) or second_track.id)
            if close and different and best_reason != "isrc" and second_reason != "weak":
                return MatchResult(
                    status="matched" if accept_ambiguous else "review",
                    track=best_track,
                    score=best_score,
                    reason="ambiguous",
                    candidate_label=label,
                )
        return MatchResult(
            status="matched",
            track=best_track,
            score=best_score,
            reason=best_reason,
            candidate_label=label,
        )
    if best_score >= 0.72:
        return MatchResult(
            status="review",
            track=best_track,
            score=best_score,
            reason=best_reason,
            candidate_label=label,
        )
    return MatchResult(status="missing", score=best_score, reason="low-score", candidate_label=label)


def find_track(client: Client, source: SourceTrack, delay: float, accept_ambiguous: bool = False) -> MatchResult:
    queries = []
    if source.isrc:
        queries.append(source.isrc)
    queries.append(f"{source.artist} {source.title}")
    queries.append(f"{source.title} {source.artist}")
    cleaned_title = strip_feat(source.title)
    if cleaned_title and cleaned_title != source.title:
        queries.append(f"{source.artist} {cleaned_title}")
    stripped_title = strip_trailing_brackets(cleaned_title or source.title)
    if stripped_title and stripped_title not in {source.title, cleaned_title}:
        queries.append(f"{source.artist} {stripped_title}")
        queries.append(stripped_title)
    queries.append(source.title)
    latin_artist = to_latin(source.artist)
    latin_title = to_latin(source.title)
    if latin_artist != source.artist.casefold() or latin_title != source.title.casefold():
        queries.append(f"{latin_artist} {latin_title}")
        queries.append(latin_title)

    collected: list[Track] = []
    seen_queries: set[str] = set()
    best = MatchResult(status="missing", reason="no-results")
    for query in queries:
        key = query.casefold()
        if key in seen_queries:
            continue
        seen_queries.add(key)
        collected.extend(search_tracks(client, query))
        best = pick_match(source, collected, accept_ambiguous=accept_ambiguous)
        if best.status == "matched" and best.reason == "isrc":
            break
        if best.status == "matched" and best.score >= 0.93:
            break
        time.sleep(delay)
    return best


def load_progress() -> dict[str, dict]:
    records: dict[str, dict] = {}
    if not PROGRESS_PATH.is_file():
        return records
    for line in PROGRESS_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        spotify_id = item.get("spotify_id")
        if spotify_id:
            records[spotify_id] = item
    return records


def append_progress(item: dict) -> None:
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PROGRESS_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def write_reports(tracks: list[SourceTrack], progress: dict[str, dict]) -> None:
    MATCHED_PATH.parent.mkdir(parents=True, exist_ok=True)
    buckets = {"matched": MATCHED_PATH, "missing": MISSING_PATH, "review": REVIEW_PATH}
    rows = {key: [] for key in buckets}
    by_id = {track.spotify_id: track for track in tracks}
    for spotify_id, item in progress.items():
        source = by_id.get(spotify_id)
        if source is None:
            continue
        status = item.get("status") or "missing"
        if status not in rows:
            status = "missing"
        rows[status].append(
            {
                "index": source.index,
                "spotify_id": source.spotify_id,
                "isrc": source.isrc,
                "artist": source.artist,
                "title": source.title,
                "album": source.album,
                "status": status,
                "score": item.get("score", ""),
                "reason": item.get("reason", ""),
                "yandex": item.get("yandex", ""),
                "track_ref": item.get("track_ref", ""),
            }
        )
    fieldnames = [
        "index",
        "spotify_id",
        "isrc",
        "artist",
        "title",
        "album",
        "status",
        "score",
        "reason",
        "yandex",
        "track_ref",
    ]
    for status, path in buckets.items():
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(sorted(rows[status], key=lambda row: row["index"]))


def load_state() -> dict:
    if not STATE_PATH.is_file():
        return {}
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def playlist_track_ids(playlist) -> set[str]:
    ids: set[str] = set()
    tracks = playlist.tracks or []
    if not tracks and hasattr(playlist, "fetch_tracks"):
        tracks = playlist.fetch_tracks() or []
    for item in tracks:
        track = getattr(item, "track", None) or item
        track_id = getattr(track, "id", None) or getattr(item, "id", None)
        if track_id is not None:
            ids.add(str(track_id))
    return ids


def ensure_playlist(client: Client, title: str, state: dict):
    kind = state.get("playlist_kind")
    if kind is not None:
        playlist = call_with_retries(lambda: client.users_playlists(kind))
        if playlist is not None:
            return playlist
    playlist = call_with_retries(
        lambda: client.users_playlists_create(title, visibility=DEFAULT_PLAYLIST_VISIBILITY)
    )
    if playlist is None:
        raise SystemExit("Яндекс не создал плейлист.")
    state["playlist_kind"] = playlist.kind
    state["playlist_title"] = playlist.title or title
    save_state(state)
    print(f"Создан плейлист «{state['playlist_title']}» (kind={playlist.kind})")
    return playlist


def insert_tracks(client: Client, playlist, refs: list[str]):
    current = playlist
    for start in range(0, len(refs), INSERT_BATCH):
        batch = refs[start : start + INSERT_BATCH]
        at = current.track_count or 0

        def _insert(kind=current.kind, revision=current.revision, position=at, chunk=batch):
            diff = Difference().add_insert(position, chunk)
            return client.users_playlists_change(kind, diff.to_json(), revision=revision)

        updated = call_with_retries(_insert)
        if updated is None:
            raise SystemExit("Яндекс не принял пачку треков.")
        current = updated
        print(f"  добавлено {min(start + len(batch), len(refs))}/{len(refs)}")
        time.sleep(INSERT_PAUSE)
    return current


def default_playlist_name(tracks: list[SourceTrack], override: Optional[str]) -> str:
    if override and override.strip():
        return override.strip()
    names = [track.playlist for track in tracks if track.playlist]
    if names:
        return names[0]
    return DEFAULT_PLAYLIST_FALLBACK


class CliHelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    pass


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Импорт CSV Spotify в плейлист Яндекс Музыки",
        formatter_class=CliHelpFormatter,
        epilog=(
            "Примеры:\n"
            "  python main.py --login\n"
            "  python main.py --dry-run --limit 20\n"
            "  python main.py --timeout 120 --delay 0.5\n"
            "  python main.py --playlist-name \"My Spotify Library\"\n"
            "  python main.py --accept-ambiguous\n"
            "  python main.py --proxy http://host:port"
        ),
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
        help="Путь к CSV с треками",
    )
    parser.add_argument(
        "--playlist-name",
        default=DEFAULT_PLAYLIST_NAME,
        help="Название плейлиста. По умолчанию берётся из колонки Playlist name, иначе «Импорт из Spotify»",
    )
    parser.add_argument(
        "--token",
        default=DEFAULT_TOKEN,
        help="Токен Яндекс Музыки. Иначе YANDEX_MUSIC_TOKEN / YANDEX_TOKEN / .env / token.txt",
    )
    parser.add_argument(
        "--login",
        action="store_true",
        default=DEFAULT_LOGIN,
        help="Войти по коду, сохранить token.txt и выйти",
    )
    parser.add_argument(
        "--proxy",
        default=DEFAULT_PROXY,
        help="HTTP/SOCKS прокси. Иначе YANDEX_MUSIC_PROXY / HTTPS_PROXY",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help="Таймаут одного HTTP-запроса к Яндексу, секунды",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_DELAY,
        help="Пауза между поисковыми запросами, секунды",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help="Обработать только первые N треков. По умолчанию все треки из CSV",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=DEFAULT_DRY_RUN,
        help="Только найти треки, плейлист не создавать",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        default=DEFAULT_RESET,
        help="Забыть прогресс и начать поиск заново",
    )
    parser.add_argument(
        "--accept-review",
        action="store_true",
        default=DEFAULT_ACCEPT_REVIEW,
        help="Добавлять в плейлист и спорные совпадения из review.csv",
    )
    parser.add_argument(
        "--accept-ambiguous",
        action="store_true",
        default=DEFAULT_ACCEPT_AMBIGUOUS,
        help="Считать ambiguous уверенными совпадениями и писать их в matched.csv",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    proxy = resolve_proxy(args.proxy)
    if args.login:
        login_and_save_token(args.timeout, proxy)
        return 0

    tracks = load_tracks(args.csv)
    if args.limit is not None:
        tracks = tracks[: max(args.limit, 0)]
    playlist_name = default_playlist_name(tracks, args.playlist_name)
    print(f"CSV: {args.csv}")
    print(f"Треков в CSV: {len(tracks)}")
    print(f"Плейлист: {playlist_name}")
    print(f"Таймаут запроса: {args.timeout:g} с")
    print(f"Пауза между поисками: {args.delay:g} с")
    print(f"Лимит треков: {args.limit if args.limit is not None else 'все'}")
    print(f"Прокси: {proxy or 'нет'}")
    print(f"Dry-run: {'да' if args.dry_run else 'нет'}")
    print(f"Добавлять review: {'да' if args.accept_review else 'нет'}")
    print(f"Принимать ambiguous: {'да' if args.accept_ambiguous else 'нет'}")

    if args.reset:
        for path in (PROGRESS_PATH, STATE_PATH, MATCHED_PATH, MISSING_PATH, REVIEW_PATH):
            if path.exists():
                path.unlink()

    token = resolve_token(args.token, args.login, args.timeout, proxy, required=not args.dry_run)
    client = build_client(token, args.timeout, proxy)
    if token:
        login = getattr(getattr(client, "me", None), "account", None)
        if login is not None:
            print(f"Аккаунт: {login.login or login.uid}")

    progress = load_progress()
    matched = review = missing = skipped = 0
    try:
        for number, source in enumerate(tracks, start=1):
            cached = progress.get(source.spotify_id)
            if cached and cached.get("status") == "matched":
                skipped += 1
                matched += 1
                continue
            print(f"[{number}/{len(tracks)}] {source.artist} - {source.title}")
            result = find_track(client, source, args.delay, accept_ambiguous=args.accept_ambiguous)
            item = {
                "spotify_id": source.spotify_id,
                "status": result.status,
                "score": round(result.score, 4),
                "reason": result.reason,
                "yandex": result.candidate_label,
                "track_ref": track_ref(result.track) if result.track is not None else "",
                "track_id": str(result.track.id) if result.track is not None else "",
            }
            append_progress(item)
            progress[source.spotify_id] = item
            if result.status == "matched":
                matched += 1
                print(f"  -> {result.candidate_label} ({result.reason}, {result.score:.2f})")
            elif result.status == "review":
                review += 1
                print(f"  ?? {result.candidate_label} ({result.reason}, {result.score:.2f})")
            else:
                missing += 1
                print("  -- не найден")
            if number % REPORT_EVERY == 0:
                write_reports(tracks, progress)
    except KeyboardInterrupt:
        write_reports(tracks, progress)
        print("\nОстановлено. Прогресс сохранён, повторный запуск продолжит с этого места.")
        return 130

    write_reports(tracks, progress)
    print(f"Найдено: {matched}, на проверку: {review}, не найдено: {missing}, из кэша: {skipped}")
    print(f"Отчёты: {MATCHED_PATH.name}, {REVIEW_PATH.name}, {MISSING_PATH.name}")

    if args.dry_run:
        print("Dry-run: плейлист не создавался.")
        return 0

    refs: list[str] = []
    for source in tracks:
        item = progress.get(source.spotify_id) or {}
        status = item.get("status")
        if status == "matched" or (args.accept_review and status == "review"):
            ref = item.get("track_ref")
            if ref:
                refs.append(ref)

    if not refs:
        print("Нечего добавлять в плейлист.")
        return 1

    state = load_state()
    playlist = ensure_playlist(client, playlist_name, state)
    existing = playlist_track_ids(playlist)
    pending = []
    seen_refs: set[str] = set()
    for ref in refs:
        track_id = ref.split(":", 1)[0]
        if track_id in existing or ref in seen_refs:
            continue
        seen_refs.add(ref)
        pending.append(ref)

    if not pending:
        print("Все найденные треки уже есть в плейлисте.")
        return 0

    print(f"Добавляю в плейлист {len(pending)} треков...")
    insert_tracks(client, playlist, pending)
    print("Готово.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
