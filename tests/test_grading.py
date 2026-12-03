from filing_qa.grading import grade_numeric, parse_gold, question_scale

M = "What is the FY2018 capital expenditure amount (in USD millions) for 3M?"
B = "What is the year end FY2018 net PPNE for 3M? Answer in USD billions."


def test_parse_gold():
    assert parse_gold("$1577.00") == (1577.0, False, 2)
    assert parse_gold("65.4%") == (65.4, True, 1)
    assert parse_gold("$400,000,000 increase.") == (400000000.0, False, 0)
    assert parse_gold("(1,577)") == (-1577.0, False, 0)
    assert parse_gold("Customer deposits") is None


def test_question_scale():
    assert question_scale(M) == 1e6
    assert question_scale(B) == 1e9
    assert question_scale("By how much did Pepsico increase its credit agreement?") == 1.0


def test_grade_numeric():
    assert grade_numeric(302.6, "USD millions", "$303.00", M, 0.01)[0]       # 0.13% off
    assert not grade_numeric(6.1, "percent", "6.2%", "margin?", 0.01)[0]     # 1.6% off
    assert grade_numeric(54.03, "percent", "0.54", "ratio?", 0.01)[0]       # percent vs ratio
    assert grade_numeric(8738, "USD millions", "$8.70", B, 0.01)[0]         # millions vs billions
    assert grade_numeric(400, "USD millions", "$400,000,000 increase.", "By how much?", 0.01)[0]
    assert grade_numeric(0.43, "percent", "0.4%", "CAGR?", 0.01)[0]         # rounds to the gold
    assert grade_numeric(5, "ratio", "Customer deposits", "?", 0.01) is None  # text gold: judge