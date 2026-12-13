"""Small helpers to run the named queries in sql/kpis.sql."""
import re
import sqlite3

import pandas as pd

from src.config import DB_PATH, SQL_DIR


def load_queries(path=SQL_DIR / "kpis.sql"):
    """Split a .sql file into {name: query} using '-- name: x' markers."""
    parts = re.split(r"^-- name: (\w+)\s*$", path.read_text(), flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def query(name_or_sql, db=DB_PATH):
    sql = load_queries().get(name_or_sql, name_or_sql)
    with sqlite3.connect(db) as con:
        return pd.read_sql_query(sql, con)
