import pytest


def test_select_ok(db):
    r = db.session().run_sql("SELECT count(*) FROM customer")
    assert r["ok"] and r["rows"] == [(1500,)]


@pytest.mark.parametrize("sql", [
    "DROP VIEW customer",
    "DELETE FROM customer",
    "COPY customer TO '/tmp/leak.csv'",
    "SELECT 1; SELECT 2",
    "SELECT * FROM read_csv('/etc/passwd')",
    "SET enable_external_access=true",
    "ATTACH '/tmp/x.db'",
])
def test_unsafe_sql_rejected(db, sql):
    r = db.session().run_sql(sql)
    assert not r["ok"]


def test_timeout_cancels_runaway_query(db):
    r = db.session().run_sql("SELECT count(*) FROM lineitem a, lineitem b, lineitem c", timeout_s=1)
    assert not r["ok"] and "exceeded" in r["error"]


def test_row_cap(db):
    r = db.session().run_sql("SELECT * FROM lineitem")
    assert r["row_count"] == 1000 and r["truncated"]


def test_describe_unknown_table(db):
    with pytest.raises(ValueError):
        db.session().describe("customer; DROP TABLE x")


def test_sessions_are_independent(db):
    a, b = db.session(), db.session()
    assert a.run_sql("SELECT 1")["ok"] and b.run_sql("SELECT 2")["ok"]

def test_schema_overview_is_compact_and_private(db):
    o = db.schema_overview()
    assert "customer (1500 rows)" in o and "c_name VARCHAR (sensitive)" in o
    assert "o_orderstatus VARCHAR {F|O|P}" in o                       # coded values visible
    assert "Customer#" not in o and "Clerk#" not in o                 # no row data, high-cardinality text hidden
    assert db.schema_overview(max_tokens=10) is None                  # too big -> caller falls back to lazy mode