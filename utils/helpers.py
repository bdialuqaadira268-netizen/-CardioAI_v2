#
import os


def create_project_directories(base_dir):

    folders = [
        "data/raw",
        "data/processed",
        "models/saved_model",
        "database",
        "reports",
        "tmp"
    ]

    for folder in folders:

        path = os.path.join(base_dir, folder)

        os.makedirs(
            path,
            exist_ok=True
        )


def print_title():

    print("=" * 45)
    print("       CardioAI ECG Analysis System")
    print("=" * 45)

