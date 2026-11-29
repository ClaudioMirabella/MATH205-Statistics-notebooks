"""Tests of the parts of build_site.py that do not need the network: corrections, the home page, the data.

.venv/Scripts/python -m pytest test_build_site.py        (from the site folder)
"""

import hashlib
import json
import shutil

import pytest

import build_site as site

NAME = "10_Discrete_Distributions.ipynb"
ENTRY = {"revision": 2, "date": "2027-02-03", "note": "Exercise 2(b): the sign of the answer was wrong."}


def test_a_notebook_keeps_its_name_until_it_is_corrected():
    assert site.published_name(NAME, {}) == NAME
    assert site.published_name(NAME, {"10": {"revision": 1}}) == NAME
    assert site.published_name(NAME, {"10": ENTRY}) == "10_Discrete_Distributions_r2.ipynb"
    assert site.published_name(NAME, {"10": {**ENTRY, "revision": 7}}) == "10_Discrete_Distributions_r7.ipynb"
    assert site.published_name("02E_More.ipynb", {"02": ENTRY}) == "02E_More.ipynb"  # 02 is not 02E
    assert site.NOTEBOOK_NAME.fullmatch(site.published_name(NAME, {"10": ENTRY}))  # still on the allow-list


def test_links_to_a_corrected_notebook_are_rewritten_everywhere_else():
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "source": [
                    "See [discrete](10_Discrete_Distributions.ipynb) and\n",
                    "[the guide](00_Index.ipynb).\n",
                ],
            },
            {"cell_type": "code", "source": ["name = '](10_Discrete_Distributions.ipynb)'\n"]},
        ]
    }
    names = {NAME: "10_Discrete_Distributions_r2.ipynb", "00_Index.ipynb": "00_Index.ipynb"}
    changed = site.with_published_links(nb, names)
    text = "".join(changed["cells"][0]["source"])
    assert "](10_Discrete_Distributions_r2.ipynb)" in text and "](00_Index.ipynb)" in text
    assert "](10_Discrete_Distributions.ipynb)" not in text
    assert changed["cells"][1]["source"] == [
        "name = '](10_Discrete_Distributions.ipynb)'\n"
    ]  # code is not touched


def test_revisions_file_is_checked(tmp_path):
    path = tmp_path / "revisions.json"
    assert site.read_revisions(path) == {}
    path.write_text(json.dumps({"notebooks": {"10": ENTRY}}), encoding="utf-8")
    assert site.read_revisions(path) == {"10": ENTRY}
    for wrong in (
        {"revision": 0},
        {"revision": "2"},
        {"revision": 2.0},
        {"revision": True},
        {"revision": 2},
        {"revision": 2, "date": "2027-02-03"},
        {"revision": 2, "date": " ", "note": "x"},
    ):
        path.write_text(json.dumps({"notebooks": {"10": wrong}}), encoding="utf-8")
        with pytest.raises(SystemExit):
            site.read_revisions(path)


def test_the_home_page_says_what_was_corrected():
    plain = {
        "file": NAME,
        "source": NAME,
        "title": "10 - Discrete distributions",
        "sessions": "Sessions 11-12",
        "correction": None,
    }
    row = site.notebook_row(plain)
    assert "?path=10_Discrete_Distributions.ipynb" in row and "Corrected" not in row
    row = site.notebook_row({**plain, "file": "10_Discrete_Distributions_r2.ipynb", "correction": ENTRY})
    assert "Corrected on 2027-02-03" in row and "your earlier copy is still in your browser" in row


def test_the_home_page_lists_only_built_notebooks_by_week():
    listing = [
        {
            "file": "00_Index.ipynb",
            "source": "00_Index.ipynb",
            "title": "00 - Start here",
            "sessions": "",
            "correction": None,
        },
        {
            "file": "03_Center_and_Spread.ipynb",
            "source": "03_Center_and_Spread.ipynb",
            "title": "03",
            "sessions": "Session 4",
            "correction": None,
        },
    ]
    page = site.landing_page(listing)
    assert "Week 2 - Probability foundations" in page and "Week 6" not in page
    assert page.index("Before you start") < page.index("Week 2")


def test_reading_order_is_inside_the_plan_and_names_each_notebook_once():
    placed = [prefix for _, prefixes in site.READING_ORDER for prefix in prefixes]
    assert set(placed) <= site.PLANNED
    for prefix in set(placed):  # once; twice only for a notebook of LISTED_TWICE (and then it is listed so)
        assert placed.count(prefix) == (2 if prefix in site.LISTED_TWICE else 1), prefix


def test_a_notebook_in_two_weeks_is_shown_in_both_and_labelled_the_second_time():
    page = site.landing_page([entry("00_Index.ipynb"), entry("05_Probability.ipynb"),
                              entry("04_Pictures.ipynb"), entry("01_First.ipynb")])
    week_2, week_3 = page.index("Week 2"), page.index("Week 3")
    first = page.index("?path=05_Probability.ipynb")
    second = page.index("?path=05_Probability.ipynb", first + 1)
    assert week_2 < first < week_3 < page.index("04_Pictures") < second
    assert page.count("?path=05_Probability.ipynb") == 2
    assert page.count(site.LISTED_TWICE["05"]) == 1 and page.index(site.LISTED_TWICE["05"]) > second
    assert page.index("05_Probability") < page.index("01_First") < week_3  # the order of Week 2 is kept


def test_notebook_20_is_in_weeks_14_and_15_labelled_the_second_time():
    # Block 4 (plan of notebooks 16-21, Decision 1): Part 1 of 20 in Week 14 (Session 28), Part 2 in Week 15
    page = site.landing_page([entry("00_Index.ipynb"), entry("19_ANOVA.ipynb"), entry("20_Charts.ipynb"),
                              entry("21_Bootstrap.ipynb")])
    week_14, week_15 = page.index("Week 14"), page.index("Week 15")
    first = page.index("?path=20_Charts.ipynb")
    second = page.index("?path=20_Charts.ipynb", first + 1)
    assert week_14 < first < week_15 < second < page.index("21_Bootstrap")
    assert page.count(site.LISTED_TWICE["20"]) == 1 and page.index(site.LISTED_TWICE["20"]) > second


def test_a_number_listed_twice_without_a_label_stops_the_build(monkeypatch):
    order = (*site.READING_ORDER, ("Week 99 - again", ("04",)))
    monkeypatch.setattr(site, "READING_ORDER", order)
    with pytest.raises(RuntimeError, match="more than once"):
        site.landing_page([entry("00_Index.ipynb"), entry("04_Pictures.ipynb")])


def test_a_label_of_listed_twice_needs_its_two_listings(monkeypatch):
    monkeypatch.setattr(site, "LISTED_TWICE", {**site.LISTED_TWICE, "04": "(again)"})
    with pytest.raises(RuntimeError, match="LISTED_TWICE"):
        site.landing_page([entry("00_Index.ipynb"), entry("04_Pictures.ipynb")])


def test_the_home_page_says_what_to_do_when_the_course_files_cannot_load():
    page = site.landing_page([entry("00_Index.ipynb")])
    assert "private" in page and "The course files could not be reached" in page


def test_the_guide_of_the_home_page_comes_from_the_library():
    parts = site.guide_parts()
    assert set(parts) == {"QUICK_START", "TYPING", "TYPING_RULE", "ERRORS", "HOW", "WORDS"}
    assert parts["QUICK_START"].count("<li>") == len(site.guide.GUIDE_START)
    assert parts["ERRORS"].count("<tr>") == len(site.guide.GUIDE_ERRORS) + 1
    page = site.LANDING.read_text(encoding="utf-8")
    for name in list(parts) + ["NOTEBOOKS"]:
        assert page.count(f"<!--{name}-->") == 1


def test_only_public_data_with_their_provenance_go_on_the_site():
    files = site.public_data_files()
    names = {p.name for p in files}
    assert {"SOURCES.md", "catalog.json", "michelson_1879.csv"} <= names
    assert all(p.parent == site.DATA for p in files)


def test_a_catalog_entry_that_is_not_public_stops_the_build(tmp_path):
    shutil.copytree(site.DATA, tmp_path / "data")
    path = tmp_path / "data" / "catalog.json"
    catalog = json.loads(path.read_text(encoding="utf-8"))
    catalog["datasets"].append({"name": "private_note", "public": False, "licence": "none"})
    path.write_text(json.dumps(catalog), encoding="utf-8")
    with pytest.raises(SystemExit, match="private_note"):
        site.public_data_files(tmp_path / "data")


def entry(name):
    return {"file": name, "source": name, "title": name[:3], "sessions": "", "correction": None}


def test_two_notebooks_with_the_same_number_stop_the_build(tmp_path):
    for name in ("03_A.ipynb", "03_B.ipynb", "02_C.ipynb"):
        (tmp_path / name).write_text("{}", encoding="ascii")
    with pytest.raises(SystemExit, match="same number"):
        site.course_notebooks(tmp_path)
    with pytest.raises(RuntimeError, match="same number"):
        site.landing_page([entry("00_Index.ipynb"), entry("03_A.ipynb"), entry("03_B.ipynb")])


def test_an_optional_notebook_goes_with_its_week():
    page = site.landing_page([entry("00_Index.ipynb"), entry("02E_More.ipynb"), entry("02_Calculus.ipynb"),
                              entry("04_Pictures.ipynb")])
    week_1, week_3 = page.index("Week 1"), page.index("Week 3")
    assert week_1 < page.index("02_Calculus") < page.index("02E_More") < week_3
    assert site.UNPLACED_HEADING not in page


def test_pinned_downloads_have_a_digest():
    assert len(site.PYODIDE_CORE_SHA256) == len(hashlib.sha256().hexdigest())
    assert all(len(digest) == len(hashlib.sha256().hexdigest()) for digest in site.PIPLITE_WHEELS.values())
    assert site.wheel_spec("ipywidgets-8.1.9-py3-none-any.whl") == "ipywidgets==8.1.9"


def test_the_icon_is_an_ico_file():
    icon = site.favicon()
    assert icon[:4] == b"\x00\x00\x01\x00" and len(icon) > site.ICON_SIZE**2 * 4
