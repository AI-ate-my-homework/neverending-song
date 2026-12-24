"""What we remember: callers by keyed hash (never the number) and the bars they let us keep."""
from __future__ import annotations

import hashlib
import hmac
import math
import pathlib
import sqlite3
import threading
import time

import numpy as np

SCHEMA = """
create table if not exists callers(id text primary key, calls int not null default 0, last_seen real, last_kind text);
create table if not exists bars(id integer primary key autoincrement, caller text not null, created real not null,
  status text not null check(status in ('pending','approved')), kind text not null, stem blob not null);
create table if not exists calls(sid text primary key, caller text not null, started real not null, seconds real not null default 0, ended int not null default 0);
create index if not exists bars_status on bars(status, id);
create index if not exists calls_started on calls(started);
"""


class Store:
    def __init__(self, folder: pathlib.Path | str, secret: str):
        folder = pathlib.Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.key = secret.encode()
        self.lock = threading.Lock()
        self.version = 0            # goes up whenever the public song may have changed
        self.db = sqlite3.connect(folder / "song.db", check_same_thread=False)
        self.db.execute("pragma journal_mode=wal")
        self.db.execute("pragma secure_delete=on")
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def _run(self, sql: str, args=()) -> list:
        with self.lock, self.db:
            return self.db.execute(sql, args).fetchall()

    def caller_id(self, number: str) -> str:
        return hmac.new(self.key, number.encode(), hashlib.sha256).hexdigest()[:32]

    # calls and limits
    def start_call(self, sid: str, caller: str) -> int:
        """Record a call. Returns how many earlier calls this caller made."""
        now = time.time()
        with self.lock, self.db:
            new = self.db.execute("insert or ignore into calls(sid,caller,started) values(?,?,?)", (sid, caller, now)).rowcount
            before = (self.db.execute("select calls from callers where id=?", (caller,)).fetchone() or (0,))[0]
            if new:
                self.db.execute("insert into callers(id,calls,last_seen) values(?,1,?) on conflict(id) do update set "
                                "calls=calls+1,last_seen=excluded.last_seen", (caller, now))
            return before if new else max(0, before - 1)

    def end_call(self, sid: str, seconds: float) -> None:
        self._run("update calls set seconds=max(seconds,?),ended=1 where sid=?", (seconds, sid))

    def minutes_today(self, reserve_seconds: float) -> int:
        """Billed minutes: every call rounds up, and one with no known end counts as a full-length call."""
        rows = self._run("select seconds,ended from calls where started>?", (time.time() - 86400,))
        return sum(max(1, math.ceil((s if ended else reserve_seconds) / 60)) for s, ended in rows)

    def calls_today(self, caller: str) -> int:
        return self._run("select count(*) from calls where caller=? and started>?", (caller, time.time() - 86400))[0][0]

    # bars
    def add_bar(self, caller: str, kind: str, stem: np.ndarray) -> int:
        blob = (np.clip(np.nan_to_num(stem), -1, 1) * 32767).astype("<i2").tobytes()
        with self.lock, self.db:
            cur = self.db.execute("insert into bars(caller,created,status,kind,stem) values(?,?,'pending',?,?)",
                                  (caller, time.time(), kind, blob))
            self.db.execute("update callers set last_kind=? where id=?", (kind, caller))
            return cur.lastrowid

    def _erase(self, sql: str, args) -> int:
        """Delete rows and also scrub the audio out of the write-ahead log on disk."""
        with self.lock:
            with self.db:
                n = self.db.execute(sql, args).rowcount
            self.version += 1
            self.db.execute("pragma wal_checkpoint(truncate)").fetchall()
        return n

    def delete_bars(self, caller: str) -> int:
        return self._erase("delete from bars where caller=?", (caller,))

    def delete_bar(self, bar: int) -> int:
        return self._erase("delete from bars where id=?", (bar,))

    def approve(self, bar: int) -> bool:
        with self.lock, self.db:
            self.version += 1
            return self.db.execute("update bars set status='approved' where id=?", (bar,)).rowcount == 1

    def stems(self, limit: int = 12, without: str = "") -> list[np.ndarray]:
        """Newest approved bar per caller, oldest first. Nothing unapproved is ever returned."""
        rows = self._run("select stem from bars where id in (select max(id) from bars where status='approved' "
                         "and caller<>? group by caller order by max(id) desc limit ?) order by id", (without, limit))
        return [np.frombuffer(r[0], "<i2") / 32767.0 for r in rows]

    def stem(self, bar: int) -> np.ndarray | None:
        rows = self._run("select stem from bars where id=?", (bar,))
        return np.frombuffer(rows[0][0], "<i2") / 32767.0 if rows else None

    def pending(self) -> list[tuple]:
        return self._run("select id,kind,created from bars where status='pending' order by id limit 100")

    def voices(self) -> int:
        return self._run("select count(distinct caller) from bars where status='approved'")[0][0]

