"""Generates the sample corpus used by the tests and the evaluation dataset.

All content is fictional ("Helios Dynamics"). The two remote-work policies
deliberately disagree, to exercise contradiction detection.

    python evaluation/make_sample_docs.py
"""
from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parent / "sample_docs"

HANDBOOK_PAGES = [
    ("Helios Dynamics Employee Handbook", [
        ("1. Working Hours", [
            "Standard working hours at Helios Dynamics are 9:00 AM to 5:30 PM, Monday to Friday. "
            "Each employee is entitled to a 45-minute unpaid lunch break. Core collaboration hours, "
            "during which all staff must be reachable, run from 10:00 AM to 3:00 PM.",
            "Overtime must be approved in advance by a line manager. Approved overtime is paid at "
            "1.5 times the regular hourly rate on weekdays and 2 times the regular rate on public holidays.",
        ]),
        ("2. Annual Leave", [
            "Full-time employees receive 24 days of paid annual leave per calendar year. Leave accrues "
            "at 2 days per month. Employees may carry over a maximum of 5 unused leave days into the next "
            "year; carried-over days expire on March 31.",
            "Leave requests of more than 3 consecutive days must be submitted at least 14 days in "
            "advance through the PeopleHub portal.",
        ]),
    ]),
    ("", [
        ("3. Sick Leave", [
            "Employees are entitled to 10 days of paid sick leave per year. A medical certificate is "
            "required for any absence longer than 2 consecutive working days. Unused sick leave does "
            "not carry over and is not paid out.",
        ]),
        ("4. Parental Leave", [
            "Primary caregivers receive 16 weeks of fully paid parental leave. Secondary caregivers "
            "receive 4 weeks of fully paid leave. Parental leave must be taken within 12 months of "
            "the birth or adoption of the child.",
        ]),
        ("5. Expense Reimbursement", [
            "Business expenses are reimbursed within 30 days of submitting an approved claim. Claims "
            "must be filed within 60 days of the expense date and include an itemised receipt. "
            "Meals during business travel are reimbursed up to $65 per day.",
        ]),
    ]),
    ("", [
        ("6. Probation and Notice", [
            "New employees serve a probation period of 90 days. During probation either party may end "
            "employment with 7 days of written notice. After probation the notice period is 30 days "
            "for staff and 60 days for managers.",
        ]),
        ("7. Learning Budget", [
            "Each employee has an annual learning budget of $1,500 for courses, books and conferences. "
            "Unused budget does not roll over. Requests above $500 require approval from the department head.",
        ]),
    ]),
]

HANDBOOK_TABLE = [
    ["Grade", "Title", "Annual Bonus Target", "Stock Options"],
    ["G1", "Associate", "5%", "0"],
    ["G2", "Senior Associate", "8%", "500"],
    ["G3", "Manager", "12%", "1,500"],
    ["G4", "Director", "18%", "4,000"],
]

SECURITY_DOC = [
    ("h", "Helios Dynamics IT Security Policy"),
    ("h", "Password Requirements"),
    ("p", "All passwords must be at least 14 characters long and include upper-case letters, "
          "lower-case letters, digits and symbols. Passwords must be rotated every 180 days. "
          "The last 8 passwords may not be reused."),
    ("h", "Multi-Factor Authentication"),
    ("p", "Multi-factor authentication (MFA) is mandatory for VPN access, email and all production "
          "systems. Hardware security keys are required for administrators; other staff may use an "
          "authenticator app. SMS codes are not an accepted second factor."),
    ("h", "Device Management"),
    ("p", "Company laptops must use full-disk encryption and lock automatically after 5 minutes of "
          "inactivity. Lost or stolen devices must be reported to the Security Operations Centre "
          "within 1 hour of discovery. Personal devices may access email only through the managed "
          "mobile application."),
    ("h", "Incident Response"),
    ("p", "Security incidents are classified into three severity levels. Severity 1 incidents must be "
          "escalated to the Chief Information Security Officer within 30 minutes. Severity 2 incidents "
          "must be triaged within 4 hours and Severity 3 incidents within 2 business days."),
    ("t", [["Data Class", "Examples", "Retention"],
           ["Public", "Marketing material", "Indefinite"],
           ["Internal", "Meeting notes, wikis", "3 years"],
           ["Confidential", "Customer contracts", "7 years"],
           ["Restricted", "Payroll, credentials", "10 years"]]),
]

REMOTE_2023 = """HELIOS DYNAMICS REMOTE WORK POLICY

Effective date: January 1, 2023

Eligibility
Employees who have completed their probation period may work remotely up to 2 days per week. Remote days must be agreed with the line manager at least one week in advance.

Equipment
Helios Dynamics provides a one-time home office allowance of $300 for remote-eligible employees. The allowance covers a monitor, keyboard or chair.

Availability
Remote employees must be reachable during core collaboration hours and must attend the weekly team meeting in person every Tuesday.
"""

REMOTE_2025 = [
    ("h", "Helios Dynamics Remote Work Policy"),
    ("p", "Effective date: March 1, 2025. This policy replaces the remote work policy dated January 1, 2023."),
    ("h", "Eligibility"),
    ("p", "Employees who have completed their probation period may work remotely up to 3 days per week. "
          "Remote days are recorded in the PeopleHub portal and do not require advance approval."),
    ("h", "Equipment"),
    ("p", "Helios Dynamics provides a one-time home office allowance of $500 for remote-eligible "
          "employees. The allowance covers a monitor, keyboard, chair or desk."),
    ("h", "Working From Abroad"),
    ("p", "Employees may work from another country for up to 20 working days per calendar year, "
          "subject to approval from the People team and the tax compliance group."),
]

PRODUCTS_CSV = """sku,product,category,unit_price_usd,warranty_months,max_payload_kg,battery_hours
HX-100,Atlas Arm,Industrial Arm,18500,24,12,
HX-200,Atlas Arm Pro,Industrial Arm,27900,36,25,
MR-10,Courier Bot,Mobile Robot,9400,12,40,8
MR-20,Courier Bot XL,Mobile Robot,14250,18,120,10
SN-5,Vision Sensor Kit,Accessory,1200,12,,
SW-1,FleetOS License (annual),Software,3600,,,
"""

SUPPORT_SHEETS = {
    "SLA": [
        ["Plan", "Monthly Price USD", "Response Time", "Support Hours", "Dedicated Engineer"],
        ["Basic", 199, "2 business days", "9-5 weekdays", "No"],
        ["Standard", 499, "8 hours", "24/5", "No"],
        ["Premium", 1299, "1 hour", "24/7", "Yes"],
    ],
    "Offices": [
        ["City", "Country", "Headcount", "Opened"],
        ["Rotterdam", "Netherlands", 140, 2016],
        ["Austin", "United States", 85, 2019],
        ["Pune", "India", 210, 2021],
    ],
}


def make_pdf(path: Path) -> None:
    import pymupdf

    doc = pymupdf.open()
    for page_no, (title, sections) in enumerate(HANDBOOK_PAGES, start=1):
        page = doc.new_page()
        y = 60.0
        if title:
            page.insert_text((60, y), title, fontsize=18, fontname="hebo")
            y += 34
        for heading, paragraphs in sections:
            page.insert_text((60, y), heading, fontsize=13, fontname="hebo")
            y += 12
            for para in paragraphs:
                rect = pymupdf.Rect(60, y, 535, y + 120)
                used = page.insert_textbox(rect, para, fontsize=10.5, fontname="helv")
                y += 120 - used + 8
            y += 14
        if page_no == 3:
            page.insert_text((60, y), "8. Bonus and Equity by Grade", fontsize=13, fontname="hebo")
            y += 16
            col_x = [60, 120, 250, 400, 535]
            for row in HANDBOOK_TABLE:
                for i, cell in enumerate(row):
                    page.draw_rect(pymupdf.Rect(col_x[i], y, col_x[i + 1], y + 20), width=0.7)
                    page.insert_text((col_x[i] + 5, y + 14), cell, fontsize=10, fontname="helv")
                y += 20
        page.insert_text((280, 800), f"Page {page_no} of {len(HANDBOOK_PAGES)}", fontsize=8)
    doc.save(path)
    doc.close()


def make_docx(path: Path, items: list) -> None:
    import docx

    document = docx.Document()
    first = True
    for kind, value in items:
        if kind == "h":
            document.add_heading(value, level=0 if first else 1)
            first = False
        elif kind == "p":
            document.add_paragraph(value)
        elif kind == "t":
            table = document.add_table(rows=len(value), cols=len(value[0]))
            for r, row in enumerate(value):
                for c, cell in enumerate(row):
                    table.cell(r, c).text = str(cell)
    document.save(path)


def make_xlsx(path: Path) -> None:
    import pandas as pd

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, rows in SUPPORT_SHEETS.items():
            pd.DataFrame(rows[1:], columns=rows[0]).to_excel(writer, sheet_name=name, index=False)


def main(out: Path = OUT) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    make_pdf(out / "employee_handbook.pdf")
    make_docx(out / "it_security_policy.docx", SECURITY_DOC)
    (out / "remote_work_policy_2023.txt").write_text(REMOTE_2023, encoding="utf-8")
    make_docx(out / "remote_work_policy_2025.docx", REMOTE_2025)
    (out / "product_catalog.csv").write_text(PRODUCTS_CSV, encoding="utf-8")
    make_xlsx(out / "support_plans.xlsx")
    return out


if __name__ == "__main__":
    print(f"Sample documents written to {main()}")
