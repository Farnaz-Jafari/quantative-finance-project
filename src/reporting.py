"""
Reporting functions for quantitative portfolio analysis.

This module is responsible for exporting analysis results
and generating a readable Markdown report.

It does not perform financial calculations.
"""

from pathlib import Path

import pandas as pd


def save_tables(
    tables: dict[str, pd.DataFrame],
    output_dir: str = "outputs/tables",
) -> None:
    """
    Save a collection of DataFrames as CSV files.

    Parameters
    ----------
    tables : dict[str, pd.DataFrame]
        Dictionary where keys are output filenames (without extension)
        and values are the corresponding DataFrames.

    output_dir : str
        Directory where CSV files will be saved.
    """

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for table_name, dataframe in tables.items():

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(
                f"{table_name} must be a pandas DataFrame."
            )

        file_path = output_path / f"{table_name}.csv"

        dataframe.to_csv(file_path)

        print(f"Saved table: {file_path}")


def save_markdown_report(
    tables: dict[str, pd.DataFrame],
    output_path: str = "outputs/analysis_report.md",
) -> None:
    """
    Generate and save a Markdown report containing analysis tables.

    Parameters
    ----------
    tables : dict[str, pd.DataFrame]
        Dictionary containing the analysis tables.

    output_path : str
        Destination path of the Markdown report.
    """

    report_file = Path(output_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)

    report_sections = [
        "# Quantitative Portfolio Analysis Report",
        "",
        "This report presents the results of the portfolio analysis, "
        "optimization, and evaluation process.",
        "",
    ]

    for table_name, dataframe in tables.items():

        section_title = table_name.replace("_", " ").title()

        report_sections.extend([
            f"## {section_title}",
            "",
            dataframe.to_markdown(),
            "",
        ])

    report_content = "\n".join(report_sections)

    report_file.write_text(
        report_content,
        encoding="utf-8",
    )

    print(f"Saved Markdown report: {report_file}")
