"""Tests of the help that statlib gives a beginner, as corrected after the review of notebooks 01-07 by a
beginner (2026-11-28): the hints under the red messages, the replies of the checks, the guide, the
curation log. Every number is made up. Run from the notebooks folder:

    python -m pytest tests/test_statlib_help.py
"""

import pandas as pd
import pytest

import statlib as sl

ROWS = 25                       # a column with more empty cells than the log lists


# --- the hints under a red message ---------------------------------------------------------------
def test_a_word_answer_without_quotes_is_told_to_use_quotes():
    hint = sl.hint_for(NameError("name 'yes' is not defined"))
    assert '"yes"' in hint and "write True" not in hint
    letter = sl.hint_for(NameError("name 'D' is not defined"))
    assert '"D"' in letter and "math.comb" in letter


def test_true_typed_in_lower_case_is_still_told_its_capital():
    assert "True" in sl.hint_for(NameError("name 'true' is not defined"))


def test_the_column_not_found_of_pandas_3_is_read():
    hint = sl.hint_for(KeyError("Column not found: period"))
    assert "'period'" in hint and "Column not found" not in hint
    assert "'speed'" in sl.hint_for(KeyError("speed"))


@pytest.mark.parametrize("name, words", [("perm", "math.perm"), ("comb", "math.comb"),
                                         ("factorial", "math.factorial")])
def test_counting_names_get_math_in_front(name, words):
    assert words in sl.hint_for(NameError(f"name '{name}' is not defined"))


def test_df_says_that_the_table_may_have_another_name():
    hint = sl.hint_for(NameError("name 'df' is not defined"))
    assert "Run" in hint and "sl.load" in hint


def test_a_function_without_np_does_not_suggest_a_number_to_copy():
    assert "np.sqrt(...)" in sl.hint_for(NameError("name 'sqrt' is not defined"))


# --- the replies of the checks --------------------------------------------------------------------
SHARE = 0.62437123              # a made-up share
VALUES = [16.55937, 16.50625, 16.60688]


def test_a_rounded_percentage_is_recognised(capsys):
    assert not sl.check("x", 62.437, SHARE)
    assert "percentage" in capsys.readouterr().out


def test_a_list_read_from_a_printed_table_gets_keep_more_digits(capsys):
    assert not sl.check("x", [16.5594, 16.5063, 16.6069], pd.Series(VALUES))
    out = capsys.readouterr().out
    assert "keep more digits" in out and "16.55937" not in out          # the answer is never shown
    assert not sl.check("x", [16.5594, 16.5063, 16.7], VALUES)
    assert "try again" in capsys.readouterr().out


def test_a_set_of_values_in_any_order(capsys):
    assert sl.check("modes", [3, 1], [1, 3], any_order=True)
    assert not sl.check("modes", [3, 1], [1, 3])
    assert "correct" in capsys.readouterr().out


def test_answered_waits_for_every_answer(capsys):
    assert not sl.answered(1, None)
    assert sl.ANSWER_LATER in capsys.readouterr().out
    assert sl.answered(1, "no", pd.Series([1, 2]))
    assert capsys.readouterr().out == ""


def test_check_choice_says_that_true_is_not_a_word(capsys):
    assert not sl.check_choice("x", True, "yes", ["yes", "no"])
    assert "True and False are not words" in capsys.readouterr().out


# --- the guide -----------------------------------------------------------------------------------
def test_no_line_of_the_guide_starts_with_capitalised_code(capsys):
    sl.guide("how")
    out = capsys.readouterr().out
    assert "Sl." not in out and "sl.source(" in out and "Upload" in out


def test_word_answers_are_typed_in_quotes_in_the_guide():
    rows = {paper: python for paper, python, _ in sl.GUIDE_TYPING}
    word_rows = [python for paper, python in rows.items() if "word answer" in paper]
    assert word_rows and '"yes"' in word_rows[0]
    assert all(python != "True, False" or "Python's own" in paper for paper, python in rows.items())


def test_the_guide_says_what_to_do_when_the_course_files_cannot_load():
    assert any("statlib" in message and "private" in meaning for message, meaning, _ in sl.GUIDE_ERRORS)


# --- the curation log -----------------------------------------------------------------------------
def test_the_log_lists_at_most_a_few_rows(capsys):
    raw = pd.DataFrame({"x [m]": [""] * ROWS + ["1.5"]})
    log = sl.CurationLog("test")
    numbers = log.to_numbers(raw, "x [m]", reason="text")
    out = capsys.readouterr().out
    assert f"and {ROWS - sl.MAX_ROWS_LISTED} more" in out
    log.drop_rows(numbers, numbers["x [m]"].isna(), reason="empty")
    out = capsys.readouterr().out
    assert f"... and {ROWS - sl.MAX_ROWS_LISTED} more" in out
    assert len(out.splitlines()) < ROWS


def test_a_file_that_was_not_uploaded_is_named_as_a_file():
    with pytest.raises(sl.DataFileError, match="upload it first"):
        sl.read_raw("my_own_file.csv")
    with pytest.raises(sl.DataFileError, match="no data set called"):
        sl.read_raw("raw_pendulum_lap")             # a course name misspelt: the course message
