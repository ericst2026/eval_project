"""Analysis reports (requirement R10). All numbers come from stored results.

* run_report:     one job - what, how, results, reliability, limitations
* compare_report: 2+ jobs vs a baseline - paired/unpaired tests, warnings
* history_report: one model (or family) over time - trends, regression alerts
* error_report:   one task of one job - why the model fails

Helpers: job_data (reading jobs), aggregate (group scores), compare (tests),
diagnostics / error_analysis (failure patterns), limitations, markdown.
"""

from evalkit.reports.compare_report import build_compare_report
from evalkit.reports.error_report import build_error_report
from evalkit.reports.history_report import build_history_report
from evalkit.reports.job_data import JobData
from evalkit.reports.run_report import build_run_report

__all__ = ["JobData", "build_compare_report", "build_error_report", "build_history_report", "build_run_report"]
