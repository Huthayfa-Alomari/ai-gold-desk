"""One meeting per closed bar, surviving restarts, with a retry cap."""
import sqlite3
from pathlib import Path

class Store:
    def __init__(self, path: Path | str = "gold_desk.db") -> None:
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS meetings("
                        "symbol TEXT, bar INTEGER, attempts INTEGER, done INTEGER, "
                        "PRIMARY KEY(symbol, bar))")

    def claim(self, symbol: str, bar: int, max_attempts: int) -> bool:
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO meetings VALUES(?,?,0,0)", (symbol, bar))
            cur = self.db.execute("UPDATE meetings SET attempts=attempts+1 WHERE symbol=? "
                                  "AND bar=? AND done=0 AND attempts<?", (symbol, bar, max_attempts))
        return cur.rowcount == 1

    def done(self, symbol: str, bar: int) -> None:
        with self.db:
            self.db.execute("UPDATE meetings SET done=1 WHERE symbol=? AND bar=?", (symbol, bar))
