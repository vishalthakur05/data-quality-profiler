import sqlite3
import pandas as pd


def run_sql_on_dataframes(
    query: str,
    curr_df: pd.DataFrame,
    base_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame | None, str | None]:
    """Executes read-only SQL queries against current_data and baseline_data in SQLite memory."""
    cleaned_q = query.strip()
    if not cleaned_q:
        return None, "Enter a SQL query to run."

    forbidden = ("drop ", "delete ", "update ", "insert ", "alter ", "attach ")
    if any(cleaned_q.lower().startswith(cmd) for cmd in forbidden):
        return None, "Only SELECT queries are permitted in the SQL Explorer."

    try:
        with sqlite3.connect(":memory:") as conn:
            curr_df.to_sql("current_data", conn, index=False, if_exists="replace")
            if base_df is not None:
                base_df.to_sql("baseline_data", conn, index=False, if_exists="replace")
            result_df = pd.read_sql_query(cleaned_q, conn)
            return result_df, None
    except Exception as exc:
        return None, f"SQL Error: {exc}"
