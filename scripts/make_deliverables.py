from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
FIG = OUT / "figures"
PDF = OUT / "pdf"
FIG.mkdir(parents=True, exist_ok=True)
PDF.mkdir(parents=True, exist_ok=True)


def load_results():
    return json.loads((ROOT / "results" / "benchmark_colab.json").read_text(encoding="utf-8"))


def make_figures(results):
    rows = results["intervals"]
    intervals = [str(x["reuse_interval"]) for x in rows]
    times = [x["mean_seconds"] for x in rows]
    speeds = [x["speedup_percent_vs_interval_1"] for x in rows]
    calls = [x["encoder_calls_per_sample"] for x in rows]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar(intervals, times, color=["#243B53", "#3C8DAD", "#6CBF84"])
    ax.set_title("Sampling time by encoder reuse interval")
    ax.set_xlabel("Reuse interval")
    ax.set_ylabel("Seconds per 32-image batch")
    for bar, value in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.3f}s", ha="center")
    fig.tight_layout()
    fig.savefig(FIG / "runtime_by_interval.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar(intervals, speeds, color=["#243B53", "#3C8DAD", "#6CBF84"])
    ax.set_title("Runtime speedup relative to baseline")
    ax.set_xlabel("Reuse interval")
    ax.set_ylabel("Speedup")
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set_ylim(0, 40)
    for bar, value in zip(bars, speeds):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.1f}%", ha="center")
    fig.tight_layout()
    fig.savefig(FIG / "runtime_speedup.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(calls, times, marker="o", linewidth=2.5, color="#3C8DAD")
    for x, y, label in zip(calls, times, intervals):
        ax.annotate(f"interval {label}", (x, y), xytext=(5, 5), textcoords="offset points")
    ax.set_title("Sampling time versus encoder calls")
    ax.set_xlabel("Encoder calls per sample")
    ax.set_ylabel("Seconds per 32-image batch")
    fig.tight_layout()
    fig.savefig(FIG / "runtime_vs_encoder_calls.png", dpi=180)
    plt.close(fig)


class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        canvas.Canvas.__init__(self, *args, **kwargs)
        self.pages = []

    def showPage(self):
        self.pages.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        page_count = len(self.pages)
        for state in self.pages:
            self.__dict__.update(state)
            self.drawRightString(7.5 * inch, 0.45 * inch, f"{self._pageNumber} / {page_count}")
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)


def build_report(results):
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleCenter", parent=styles["Title"], alignment=TA_CENTER, fontSize=22, leading=28, textColor=colors.HexColor("#243B53"), spaceAfter=12))
    styles.add(ParagraphStyle(name="SubCenter", parent=styles["Normal"], alignment=TA_CENTER, fontSize=10.5, leading=15, textColor=colors.HexColor("#52606D"), spaceAfter=18))
    styles.add(ParagraphStyle(name="H1Custom", parent=styles["Heading1"], fontSize=15, leading=19, textColor=colors.HexColor("#243B53"), spaceBefore=12, spaceAfter=6))
    styles.add(ParagraphStyle(name="BodyCustom", parent=styles["BodyText"], fontSize=9.5, leading=14, spaceAfter=7))
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=8, leading=11, textColor=colors.HexColor("#52606D")))

    doc = BaseDocTemplate(str(PDF / "final_report.pdf"), pagesize=letter, rightMargin=0.68 * inch, leftMargin=0.68 * inch, topMargin=0.62 * inch, bottomMargin=0.65 * inch)
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
    doc.addPageTemplates([PageTemplate(id="main", frames=frame)])
    story = []
    story.append(Paragraph("DDPM Feature Reuse for Faster Sampling", styles["TitleCenter"]))
    story.append(Paragraph("Graduate Deep Learning Project<br/>Ramraj Panesar", styles["SubCenter"]))
    story.append(Paragraph("Abstract", styles["H1Custom"]))
    story.append(Paragraph("This project studies feature reuse during diffusion-model inference. A compact CIFAR-10 DDPM provides the foundational baseline, while a cached-encoder sampler adapts the feature-reuse idea from Faster Diffusion. In the verified Colab run, reuse interval 2 reduced measured sampling time by 22.0% and interval 4 reduced it by 31.5% relative to interval 1. Official FID was computed on 1,000 generated images per condition; the conclusion is limited to this small-scale adaptation.", styles["BodyCustom"]))
    sections = [
        ("1. Research question and hypothesis", "Can reusing UNet encoder features across adjacent denoising steps reduce DDPM sampling time while preserving generated-image quality? The hypothesis predicts that interval 2 will reduce runtime with a small quality change, while interval 4 will provide a larger speedup with a greater risk of visual degradation."),
        ("2. Paper synthesis", "Ho, Jain, and Abbeel introduced DDPMs as a learned reverse process that removes noise through repeated denoising steps. Those repeated neural-network evaluations create an inference bottleneck. Li et al.'s Faster Diffusion identifies temporal redundancy in UNet encoder features and reduces computation by reusing those features across nearby denoising steps. The technical connection is computational: this project keeps the DDPM objective and compact UNet baseline, then changes only inference-time encoder recomputation."),
        ("3. Implementation", "The implementation trains a compact UNet on CIFAR-10 at 32 by 32 pixels. It uses a linear beta schedule, 1,000 diffusion steps, 100 sampling steps, AdamW optimization, and a 20,000-step training budget. The baseline recomputes the encoder every sampling step. The modification caches the latest encoder features and reuses them according to intervals 2 and 4. The project is an educational adaptation, not a reproduction of the original large text-to-image systems."),
        ("4. Experimental setup", "The verified Colab experiment used a T4 GPU, a controlled 45,000-image training split and 5,000-image validation split, a 32-image benchmark batch, 100 sampling steps, a warm-up pass, CUDA synchronization, and three timed repetitions per interval. The same trained checkpoint and matched seeds were used for the baseline and modified samplers."),
    ]
    for title, text in sections:
        story.append(Paragraph(title, styles["H1Custom"]))
        story.append(Paragraph(text, styles["BodyCustom"]))
    story.append(PageBreak())
    story.append(Paragraph("5. Runtime results", styles["H1Custom"]))
    table_data = [["Reuse interval", "Mean +/- SD", "Encoder calls", "Speedup"]]
    for row in results["intervals"]:
        table_data.append([str(row["reuse_interval"]), f"{row['mean_seconds']:.3f} +/- {row['std_seconds']:.3f} s", str(row["encoder_calls_per_sample"]), f"{row['speedup_percent_vs_interval_1']:.1f}%"])
    table = Table(table_data, colWidths=[1.35 * inch, 1.45 * inch, 1.45 * inch, 1.35 * inch])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243B53")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D9D9D9")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F5F7FA")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(table)
    story.append(Spacer(1, 10))
    story.append(Image(str(FIG / "runtime_by_interval.png"), width=6.5 * inch, height=3.64 * inch))
    story.append(Paragraph("Figure 1. Verified Colab runtime benchmark. Lower is better.", styles["Small"]))
    story.append(PageBreak())
    story.append(Paragraph("6. Runtime efficiency analysis", styles["H1Custom"]))
    story.append(Paragraph("Interval 2 cuts the encoder-call count in half and reduces measured batch time by 22.0%. Interval 4 reduces the encoder-call count to one quarter of the baseline and reduces measured batch time by 31.5%. The improvement is smaller than the theoretical call reduction because the decoder, tensor operations, and fixed sampling overhead remain present.", styles["BodyCustom"]))
    story.append(Image(str(FIG / "runtime_speedup.png"), width=6.5 * inch, height=3.64 * inch))
    story.append(Paragraph("Figure 2. Measured speedup relative to interval 1.", styles["Small"]))
    story.append(Image(str(FIG / "runtime_vs_encoder_calls.png"), width=6.5 * inch, height=3.64 * inch))
    story.append(Paragraph("Figure 3. Runtime decreases as encoder calls decrease in this compact model.", styles["Small"]))
    story.append(PageBreak())
    story.append(Paragraph("7. Quality evaluation status", styles["H1Custom"]))
    story.append(Paragraph("The completed Colab quality cell generated 1,000 images per seed and interval and computed official FID and KID with torchmetrics. Across seeds 7001, 7002, and 7003, FID was 104.846 +/- 0.979 for interval 1, 105.615 +/- 1.847 for interval 2, and 114.222 +/- 2.933 for interval 4. KID was 0.046859 +/- 0.001880, 0.048055 +/- 0.003066, and 0.048337 +/- 0.003322, respectively. Interval 4 was fastest but had worse quality; interval 2 stayed close to baseline. Matched visual grids for intervals 1, 2, and 4 remain available in Colab.", styles["BodyCustom"]))
    story.append(Paragraph("8. Limitations and conclusion", styles["H1Custom"]))
    story.append(Paragraph("The experiment uses a small model, low-resolution images, one completed training run, limited compute, and 1,000 images per seed-condition across three seeds. Runtime savings may differ on larger UNets, and larger reuse intervals may introduce temporal inconsistency or visual artifacts. The evidence supports an inference-efficiency benefit and a measurable quality tradeoff in this compact CIFAR-10 setting, but it does not establish quality preservation or generalization to large text-to-image systems.", styles["BodyCustom"]))
    story.append(Paragraph("9. Links and references", styles["H1Custom"]))
    story.append(Paragraph("Colab notebook: <link href='https://colab.research.google.com/drive/1PP28NG3CYm-XnY-b9_JJhOB7WJ4qyJum' color='blue'>open the verified Colab notebook</link><br/>GitHub repository: <link href='https://github.com/rmrjSP/267Project' color='blue'>rmrjSP/267Project</link><br/><br/>Ho, J., Jain, A., and Abbeel, P. Denoising Diffusion Probabilistic Models. NeurIPS 2020. <link href='https://arxiv.org/abs/2006.11239' color='blue'>paper link</link><br/>Li, T. et al. Faster Diffusion: Rethinking the Role of the Encoder for Diffusion Model Inference. NeurIPS 2024. <link href='https://proceedings.neurips.cc/paper_files/paper/2024/hash/9ad996b5c45130de2bc00b60d8607904-Abstract-Conference.html' color='blue'>paper link</link>", styles["BodyCustom"]))
    doc.build(story, canvasmaker=NumberedCanvas)


def build_slides(results):
    path = PDF / "presentation_slides.pdf"
    c = canvas.Canvas(str(path), pagesize=landscape((13.333 * inch, 7.5 * inch)))
    width, height = landscape((13.333 * inch, 7.5 * inch))
    colorset = {"navy": colors.HexColor("#102A43"), "blue": colors.HexColor("#3C8DAD"), "green": colors.HexColor("#6CBF84"), "light": colors.HexColor("#F5F7FA"), "gray": colors.HexColor("#52606D")}

    def slide(title, body=None, image=None, footer="Ramraj Panesar | DDPM Feature Reuse"):
        c.setFillColor(colorset["light"]); c.rect(0, 0, width, height, fill=1, stroke=0)
        c.setFillColor(colorset["navy"]); c.rect(0, height - 0.23 * inch, width, 0.23 * inch, fill=1, stroke=0)
        c.setFillColor(colorset["navy"]); c.setFont("Helvetica-Bold", 26); c.drawString(0.65 * inch, height - 0.8 * inch, title)
        if body:
            text = c.beginText(0.75 * inch, height - 1.35 * inch); text.setFont("Helvetica", 17); text.setLeading(25); text.setFillColor(colorset["navy"])
            for line in body:
                text.textLine(line)
            c.drawText(text)
        if image:
            c.drawImage(str(image), 0.75 * inch, 0.9 * inch, width=6.3 * inch, height=3.55 * inch, preserveAspectRatio=True, anchor="sw")
        c.setFillColor(colorset["gray"]); c.setFont("Helvetica", 9); c.drawString(0.65 * inch, 0.42 * inch, footer)
        c.showPage()

    slide("DDPM Feature Reuse for Faster Sampling", ["Compact CIFAR-10 study", "Foundational DDPM plus Faster Diffusion", "Ramraj Panesar"])
    slide("Diffusion sampling bottleneck", ["The reverse process repeatedly evaluates a denoising UNet.", "Encoder recomputation creates a target for inference-time optimization."])
    slide("DDPM foundation", ["DDPM learns to reverse a gradual noising process.", "This project keeps the noise-prediction objective and iterative reverse process."])
    slide("Faster Diffusion connection", ["Recent work identifies redundancy in nearby UNet encoder representations.", "This project isolates that computational idea in a compact DDPM."])
    slide("Question and hypothesis", ["Question: can encoder-feature reuse reduce sampling time while preserving quality?", "Hypothesis: interval 2 is a conservative tradeoff; interval 4 is faster but riskier."])
    slide("Baseline and modification", ["Baseline: recompute the encoder at every step.", "Modification: cache encoder features and reuse them on intermediate steps.", "The decoder still runs at every step."], FIG / "runtime_vs_encoder_calls.png")
    slide("Experimental setup", ["CIFAR-10 | 32 by 32 images | compact UNet", "20,000 training steps | 100 sampling steps | T4 GPU", "Reuse intervals 1, 2, and 4 | matched seeds"])
    slide("Runtime results", ["Interval 1: 1.322 s per batch", "Interval 2: 1.031 s, 22.0% faster", "Interval 4: 0.906 s, 31.5% faster"], FIG / "runtime_by_interval.png")
    slide("Quality results", ["Repeated-seed official metrics, 1,000 images/seed/condition:", "FID: 1 = 104.846 +/- 0.979 | 2 = 105.615 +/- 1.847 | 4 = 114.222 +/- 2.933", "KID: 1 = 0.046859 | 2 = 0.048055 | 4 = 0.048337", "Interval 4 was fastest but had worse quality."], FIG / "runtime_speedup.png")
    slide("Matched sample grids", ["Inspect the Colab grids for intervals 1, 2, and 4.", "Look for artifacts, loss of detail, or visible drift as reuse becomes more aggressive.", "Colab link is included in the final report."])
    slide("Limitations", ["Small model and low-resolution dataset", "One completed training run and limited compute", "Results do not directly generalize to large text-to-image systems"])
    slide("Conclusion and next step", ["Feature reuse improved sampling efficiency in this compact experiment.", "Interval 2 is the practical compromise; interval 4 is faster but worse on FID and KID.", "Next: test more seeds, more images, and a larger model."])
    c.save()


if __name__ == "__main__":
    data = load_results()
    make_figures(data)
    build_report(data)
    build_slides(data)
    print(f"Created {PDF / 'final_report.pdf'}")
    print(f"Created {PDF / 'presentation_slides.pdf'}")
