"""SQLite persistence layer."""
import sqlite3
import pandas as pd
import config


def connect():
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(config.DB_PATH)


def write(df: pd.DataFrame, table: str, index=True, index_label="date"):
    with connect() as c:
        df.to_sql(table, c, if_exists="replace", index=index,
                  index_label=index_label if index else None)


def query(sql: str, params=(), date_col="date"):
    """Run SQL; if a `date` column is returned it is parsed and set as index."""
    with connect() as c:
        df = pd.read_sql_query(sql, c, params=params)
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.set_index(date_col)
    return df


def read(table):
    return query(f"SELECT * FROM {table}")


# Example analytical query (backtest exceptions by year):
EXCEPTIONS_BY_YEAR_SQL = """
SELECT method, alpha, substr(date,1,4) AS year,
       COUNT(*) AS days, SUM(exception) AS exceptions,
       ROUND(100.0*SUM(exception)/COUNT(*),2) AS exception_rate_pct
FROM backtest_series GROUP BY method, alpha, year ORDER BY method, alpha, year;
"""
