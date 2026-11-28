# Final Submission Quality Checklist

## Project evidence

- [x] Foundational DDPM paper selected.
- [x] Recent NeurIPS paper selected.
- [x] Technical connection explained.
- [x] Research question and hypothesis written.
- [x] Baseline and feature-reuse modification implemented.
- [x] 20,000-step T4 training run completed in Colab.
- [x] Runtime benchmark completed for intervals 1, 2, and 4.
- [x] Matched visual sample grids generated in Colab.
- [ ] FID/KID values recorded for 1,000 images per condition.
- [ ] Multi-seed quality analysis completed.

## Repository and notebook

- [x] README documents setup, commands, papers, attribution, and limitations.
- [x] Local notebook includes explanatory markdown and opt-in quality-evaluation code.
- [x] Benchmark results stored in `results/benchmark_colab.json`.
- [x] Smoke-test command exists.
- [ ] Local smoke test passes; currently blocked because PyTorch is not installed in the workstation runtime.
- [ ] Public GitHub URL inserted into the report and README.

## PDFs

- [x] Report PDF generated.
- [x] Presentation PDF generated.
- [x] Report rendered to PNG and visually inspected.
- [x] Presentation rendered to PNG and visually inspected.
- [x] Report table includes mean, standard deviation, encoder calls, and speedup.
- [x] Report includes clickable Colab and paper links.
- [ ] GitHub link is clickable after the public repository URL is known.
- [ ] Replace pending quality language after FID/KID evaluation.
- [ ] Add sample-grid figure to the report or presentation if exporting the Colab grids locally.

## Submission

- [ ] Confirm Colab access for the instructor.
- [ ] Confirm GitHub repository access for the instructor.
- [ ] Upload `final_report.pdf` to Canvas.
- [ ] Upload `presentation_slides.pdf` to Canvas.
