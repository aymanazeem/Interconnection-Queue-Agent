"""Write data/fixtures/sample_study.pdf, the synthetic study report the tests read.

The tests need a small, readable PDF laid out like a PJM system impact study, with a cost
summary, upgrade descriptions and a studied capacity. This one is invented: the project
and its figures belong to the fixture panel's made-up ac2115 row, whose queue number,
county and substations are real names used only as labels. Every page says it is not a
PJM document. Rebuild it with python -m tests.make_sample_study.
"""

import fitz

from src.config import settings

NOTICE = (
    "Synthetic test document for the Interconnection Queue Agent repository. It is not a PJM "
    "report: the project and every figure are invented, and the queue number, county and "
    "substation names are used only as labels."
)

PAGES = [
    """Generation Interconnection
System Impact Study Report
for Queue Project AC2-115
Gray Solar, Frederick County, Virginia

1 Introduction
This report describes the system impact study for a proposed 150 MW solar generating
facility, Gray Solar. The interconnection customer requested 150 MW of energy, of which
57 MW is capacity interconnection rights. The project was studied at 150 MW.

2 Point of Interconnection
The project will connect to the Doubs 230 kV substation through a new breaker position.

3 Commercial Probability
The study assumed a commercial probability of 53 percent for projects in this queue window.
""",
    """4 Cost Summary
The AC2-115 interconnection request will be responsible for the following costs:

Description                                         Total Cost
Attachment Facilities                               $ 1,200,000
Direct Connection Network Upgrades                  $ 3,400,000
Non Direct Connection Network Upgrades              $ 900,000
Allocation for New System Upgrades                  $ 21,500,000
Contribution for Previously Identified Upgrades     $ 4,000,000
Total Costs                                         $ 31,000,000

5 Network Upgrades
The study found that the project overloads the Doubs to Mount Storm 230 kV line under a
single contingency. Reconductoring 12 miles of the line is estimated at $21,500,000, and the
project is allocated the full cost. The project also contributes $4,000,000 towards a
transformer replacement identified for earlier queue projects.
""",
    """6 Schedule
The transmission owner estimates 36 months to design and build the network upgrades once
an interconnection service agreement is signed.

7 Notes
The estimates in this report are preliminary and were made without detailed engineering.
If earlier queued projects withdraw or change their requests, the cost allocation may change.
""",
]


def build() -> None:
    document = fitz.open()
    for text in PAGES:
        page = document.new_page()
        # a fixed width font keeps the cost table's columns aligned. a negative return means
        # the text did not fit its box.
        body = page.insert_textbox(fitz.Rect(56, 56, 556, 700), text, fontname="cour", fontsize=9)
        notice = page.insert_textbox(fitz.Rect(56, 730, 556, 790), NOTICE, fontname="helv", fontsize=8)
        if body < 0 or notice < 0:
            raise ValueError("a page's text does not fit, shorten it or enlarge the box")
    document.set_metadata({"title": "Synthetic study report, test fixture", "producer": "", "creator": ""})
    document.save(settings.sample_study_pdf, garbage=4, deflate=True, no_new_id=True)
    document.close()


if __name__ == "__main__":
    build()
