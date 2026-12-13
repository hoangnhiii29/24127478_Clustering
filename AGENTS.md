# Project Instructions

## Confirmed Platform Override

The instructor has explicitly approved replacing Marimo and Molab with Jupyter Notebook and Google Colab because Molab's waitlist cannot accommodate the project deadline.

This decision overrides the original notebook platform requirements in `clustering-paper.md`.

## Mandatory Requirements

- Use Jupyter Notebook (`.ipynb`) for all experimental notebooks.
- Use Google Colab as the hosted execution platform.
- Keep reusable algorithm implementations and utility modules in `src/` as Python (`.py`) files.
- Do not create Marimo notebooks or use Molab.
- Ensure every experimental notebook can execute successfully with Run All on Google Colab.
- Include Markdown cells explaining each experimental step.
- Use Weights & Biases (W&B) for experiment tracking.
- Preserve experimental reproducibility through fixed random seeds and documented configurations.
- Implement TANGO independently based on the original paper.
- Preserve scientific logic, experiment design, hyperparameters, evaluation methods and existing results during notebook maintenance.
- Validate logic equivalence and clean execution of replacement notebooks before removing legacy notebook files. Keep reusable `src/` modules and standalone `experiments/` runners as Python files.
- Use the portable `requirements-colab.txt` for Google Colab; keep environment setup and configuration explicit in each notebook.
- Distinguish local fresh-kernel Run All evidence from verified Google Colab execution. Never claim hosted execution or invent notebook/W&B links.
- Keep W&B available in experiment runners and notebooks; use offline tracking when authentication is unavailable, and preserve existing tracking records.

All other requirements in `clustering-paper.md` remain unchanged.
