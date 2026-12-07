# main.py
import os

from utils.helpers import (
    create_project_directories,
    print_title
)

from download_data import download_dataset

from preprocessing.ecg_preprocessing import (
    prepare_dataset
)

from models.train_ml import train_model

from evaluation.evaluate_model import evaluate_model

from explainable_ai.explain import explain_model

from database.database import create_tables

from reports.report_generator import generate_report


def main():

    base_dir = os.path.dirname(
        os.path.abspath(__file__)
    )

    create_project_directories(base_dir)

    print_title()

    # Step 1: Download ECG data
    print("\nStep 1: Downloading dataset")
    download_dataset()

    # Step 2: Process ECG data
    print("\nStep 2: Processing ECG signals")
    prepare_dataset()

    # Step 3: Train AI model
    print("\nStep 3: Training model")
    train_model()

    # Step 4: Evaluate model
    print("\nStep 4: Evaluating model")
    accuracy = evaluate_model()

    # Step 5: Explain AI model
    print("\nStep 5: Explaining model")
    explain_model()

    # Step 6: Create database
    print("\nStep 6: Creating database")
    create_tables()

    # Step 7: Generate report
    print("\nStep 7: Generating report")
    generate_report(accuracy)

    print("\nCardioAI project completed!")


if __name__ == "__main__":
    main ()
