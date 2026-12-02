from sqlagent.privacy import is_sensitive, redact_rows


def test_sensitive_columns():
    for c in ["c_name", "c_phone", "c_address", "o_comment", "user_email"]:
        assert is_sensitive(c), c
    for c in ["c_mktsegment", "o_totalprice", "p_name"]:
        assert not is_sensitive(c), c


def test_redact_rows():
    rows = redact_rows(["c_name", "c_acctbal"], [("Customer#1", 5)])
    assert rows == [("[REDACTED]", "5")]


def test_describe_masks_pii(db):
    d = db.session().describe("customer")
    flat = str(d["sample_rows"])
    assert "Customer#" not in flat and "[REDACTED]" in flat
    assert any(r[3] != "[REDACTED]" for r in d["sample_rows"])   # nationkey still visible