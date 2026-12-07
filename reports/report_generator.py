
import os
from datetime import datetime

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(REPORT_DIR, exist_ok=True)


def generate_report(accuracy):

    date = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    report = f"""
========================================
             CardioAI Report
========================================

Project:
CardioAI - ECG Analysis System

Date:
{date}

Model:
Random Forest

Accuracy:
{accuracy:.4f}

Important Note:
This is an educational research result.
It is not a medical diagnosis.

========================================
"""

    file_path = os.path.join(
        REPORT_DIR,
        "model_report.txt"
    )

    with open(
        file_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    print("Report generated:", file_path)


if __name__ == "__main__":

    generate_report(0.0)
# report_generator.py
