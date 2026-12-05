"""
VISION - hallucination-aware chest X-ray reporting (Gradio interface).

Run:  python scripts/run_ui.py
"""

import html
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import gradio as gr  # noqa: E402

from src.user_interface_module import report_service as rs  # noqa: E402

# ------------------------------------------------------------------ #
#  Design tokens                                                     #
# ------------------------------------------------------------------ #
LIGHTBOX = "#1B2430"
PAPER = "#F5F7F9"
INK = "#18212B"
MUTED = "#5B6B7A"
SUPPORTED = "#2E7D6B"
FLAGGED = "#B42318"
ACTION = "#2457C5"

theme = gr.themes.Base(
    font=[gr.themes.GoogleFont("Public Sans"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "monospace"],
    radius_size=gr.themes.sizes.radius_sm,
    spacing_size=gr.themes.sizes.spacing_md,
).set(
    body_background_fill=PAPER,
    body_text_color=INK,
    body_text_color_subdued=MUTED,
    block_background_fill="#FFFFFF",
    block_border_color="#DCE2E8",
    block_label_text_color=MUTED,
    block_title_text_color=INK,
    border_color_primary="#DCE2E8",
    input_background_fill="#FFFFFF",
    button_primary_background_fill=ACTION,
    button_primary_background_fill_hover="#1C47A3",
    button_primary_text_color="#FFFFFF",
    button_secondary_background_fill="#FFFFFF",
    button_secondary_border_color="#C5CED8",
    checkbox_background_color_selected=ACTION,
    checkbox_border_color_selected=ACTION,
    color_accent=ACTION,
    color_accent_soft="#E3EAF8",
)

CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');

.gradio-container {{ max-width: 1240px !important; margin: 0 auto !important; }}
footer {{ display: none !important; }}
.html-container .prose {{ max-width: none !important; }}
.html-container .prose table.scores, .html-container .prose table.scores tr,
.html-container .prose table.scores th, .html-container .prose table.scores td {{
  border: 0 !important; background: transparent !important; }}
.html-container .prose table.scores th {{ border-bottom: 1px solid #DCE2E8 !important; white-space: nowrap; }}
.html-container .prose table.scores td {{ border-bottom: 1px solid #EEF1F4 !important; }}

/* ---------- masthead ---------- */
#masthead {{ display: flex; align-items: flex-end; justify-content: space-between;
  gap: 24px; padding: 28px 4px 20px; border-bottom: 1px solid #DCE2E8; margin-bottom: 8px; }}
#masthead .word {{ font-size: 44px; line-height: 1; font-weight: 800; letter-spacing: 0.14em;
  color: {INK}; margin: 0; }}
#masthead .tag {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 19px;
  color: {MUTED}; margin: 8px 0 0; }}
#masthead .meta {{ text-align: right; font-size: 13px; color: {MUTED}; line-height: 1.6; }}
#masthead .meta strong {{ color: {INK}; font-weight: 600; }}

/* ---------- lightbox (image side) ---------- */
.lightbox {{ background: {LIGHTBOX} !important; border-radius: 6px !important; padding: 18px !important;
  --block-background-fill: #232E3C; --block-border-color: #33404F; --border-color-primary: #33404F;
  --body-text-color: #E6EBF0; --block-label-text-color: #9FB0C0; --block-title-text-color: #E6EBF0;
  --body-text-color-subdued: #9FB0C0; --input-background-fill: #232E3C;
  --block-label-background-fill: #232E3C; --checkbox-label-background-fill: #232E3C;
  --checkbox-label-background-fill-selected: #2B3848; --checkbox-label-text-color: #E6EBF0;
  --checkbox-label-text-color-selected: #FFFFFF; --checkbox-label-border-color: #33404F;
  --checkbox-label-border-color-selected: #6E93E6; --checkbox-background-color: #1B2430; }}
.lightbox .image-frame img, .lightbox img {{ filter: none; }}
.lightbox .hint {{ color: #9FB0C0; font-size: 13px; margin: 2px 2px 0; }}
.lightbox .examples-holder button {{ background: #232E3C !important; }}

/* ---------- report sheet ---------- */
.sheet {{ background: #FFFFFF; border: 1px solid #DCE2E8; border-radius: 6px;
  padding: 30px 34px 26px; min-height: 560px; }}
.sheet .head {{ display: grid; grid-template-columns: 1fr auto; gap: 4px 24px;
  padding-bottom: 14px; border-bottom: 2px solid {INK}; margin-bottom: 20px; }}
.sheet .head h2 {{ margin: 0; font-size: 20px; font-weight: 700; color: {INK}; }}
.sheet .head .sub {{ font-size: 13px; color: {MUTED}; }}
.sheet .head .right {{ text-align: right; font-size: 13px; color: {MUTED}; }}
.sheet h3 {{ font-size: 15px; font-weight: 700; color: {INK}; margin: 22px 0 8px; }}
.sheet .body {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 18px;
  line-height: 1.75; color: {INK}; max-width: 68ch; }}
.v {{ padding: 1px 0; text-decoration-thickness: 2px; text-underline-offset: 5px; }}
.v-supported {{ text-decoration: underline {SUPPORTED}; text-decoration-thickness: 2px; }}
.v-flagged {{ background: #FBE9E7; text-decoration: underline wavy {FLAGGED}; text-decoration-thickness: 1.5px; }}
.v-unchecked {{ text-decoration: underline dotted {MUTED}; }}
.v-normal, .v-other {{ color: {INK}; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 18px; font-size: 13px; color: {MUTED}; margin-top: 16px; }}
.legend span::before {{ content: ""; display: inline-block; width: 22px; height: 0; margin-right: 7px;
  vertical-align: middle; border-bottom: 2px solid; }}
.legend .l-s::before {{ border-color: {SUPPORTED}; }}
.legend .l-f::before {{ border-bottom: 2px dashed {FLAGGED}; }}
.legend .l-u::before {{ border-bottom: 2px dotted {MUTED}; }}
table.scores {{ width: 100%; border-collapse: collapse; font-size: 14px; margin-top: 4px; }}
table.scores th {{ text-align: left; font-weight: 600; color: {MUTED}; padding: 6px 8px;
  border-bottom: 1px solid #DCE2E8; }}
table.scores td {{ padding: 8px; border-bottom: 1px solid #EEF1F4; vertical-align: middle; }}
table.scores td.num {{ font-variant-numeric: tabular-nums; text-align: right; width: 70px; }}
.bar {{ position: relative; height: 8px; background: #EEF1F4; border-radius: 4px; min-width: 120px; }}
.bar i {{ position: absolute; left: 0; top: 0; bottom: 0; border-radius: 4px; }}
.verdict-s {{ color: {SUPPORTED}; font-weight: 600; }}
.verdict-f {{ color: {FLAGGED}; font-weight: 600; }}
.verified {{ background: #F1F6F4; border-left: 3px solid {SUPPORTED}; padding: 12px 16px;
  font-family: 'Source Serif 4', Georgia, serif; font-size: 17px; line-height: 1.7; }}
.note {{ font-size: 14px; color: {MUTED}; margin-top: 14px; }}
.error {{ border-left: 3px solid {FLAGGED}; background: #FDF3F2; padding: 14px 16px; font-size: 15px; }}
.empty {{ color: {MUTED}; font-size: 16px; line-height: 1.7; max-width: 46ch; padding-top: 70px; margin: 0 auto; }}
.empty b {{ color: {INK}; }}

/* ---------- how it works ---------- */
.flow {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 0; margin: 10px 0 26px; }}
.flow > div {{ padding: 14px 20px 14px 0; border-top: 2px solid #C5CED8; margin-right: 18px; }}
.flow .n {{ font-size: 13px; color: {MUTED}; }}
.flow h4 {{ margin: 6px 0 6px; font-size: 16px; color: {INK}; }}
.flow p {{ margin: 0; font-size: 14px; color: {MUTED}; line-height: 1.55; }}
.prose {{ max-width: 72ch; font-size: 15px; line-height: 1.7; color: {INK}; }}
.prose h3 {{ font-size: 16px; margin: 22px 0 6px; }}
.disclaimer {{ font-size: 13px; color: {MUTED}; border-top: 1px solid #DCE2E8; padding-top: 12px; margin-top: 26px; }}

@media (max-width: 860px) {{
  #masthead {{ flex-direction: column; align-items: flex-start; }}
  #masthead .meta {{ text-align: left; }}
  .flow {{ grid-template-columns: 1fr 1fr; }}
  .sheet {{ padding: 20px; }}
}}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
"""

# ------------------------------------------------------------------ #
#  HTML renderers                                                    #
# ------------------------------------------------------------------ #

MODEL_CHOICES = [(f"{label}", key) for key, (label, _) in rs.MODELS.items()]


def masthead_html() -> str:
    return f"""
    <div id="masthead">
      <div>
        <p class="word">VISION</p>
        <p class="tag">Chest X-ray reports that show their evidence.</p>
      </div>
      <div class="meta">
        Hallucination-aware report generation on the IU X-ray dataset<br>
        <strong>{html.escape(rs.device_label())}</strong>
      </div>
    </div>"""


def empty_sheet() -> str:
    return """
    <div class="sheet"><div class="empty">
      <b>Upload a chest X-ray to start.</b><br>
      The model writes a report, then every finding it mentions is checked against the
      image. Claims the image does not support are flagged in red, so you can see
      exactly where the model may be hallucinating.
    </div></div>"""


def error_sheet(model_key: str, message: str) -> str:
    label = rs.MODELS.get(model_key, (model_key, ""))[0]
    return f"""
    <div class="sheet">
      <div class="head"><div><h2>{html.escape(label)} could not run</h2></div></div>
      <div class="error">{html.escape(message)}</div>
      <p class="note">Try Moondream2 or CLIP retrieval, which run without a GPU.
      Models download from Hugging Face the first time they are used.</p>
    </div>"""


def report_sheet(model_key: str, analysis: rs.Analysis, seconds: float) -> str:
    label = rs.MODELS[model_key][0]
    spans = []
    for s in analysis.sentences:
        title = f' title="Findings: {", ".join(s.findings)}"' if s.findings else ""
        spans.append(f'<span class="v v-{s.status}"{title}>{html.escape(s.text)}</span>')
    body = " ".join(spans)

    n_flag = len(analysis.flagged)
    n_checked = sum(1 for s in analysis.sentences if s.status in ("supported", "flagged"))
    if n_checked:
        summary = (f"{n_flag} of {n_checked} finding sentences flagged" if n_flag
                   else f"All {n_checked} finding sentences supported by the image")
    else:
        summary = "No findings to verify"

    rows = []
    for finding, (pos, neg) in sorted(analysis.finding_scores.items()):
        ok = pos > neg
        # BioViL-T cosine similarities are roughly in [-1, 1]; map to a 0-100% bar
        w_pos = max(0.0, min(1.0, (pos + 1) / 2)) * 100
        rows.append(f"""
        <tr><td>{html.escape(finding.replace('_', ' '))}</td>
            <td><div class="bar"><i style="width:{w_pos:.0f}%;background:{SUPPORTED if ok else FLAGGED}"></i></div></td>
            <td class="num">{pos:+.3f}</td><td class="num">{neg:+.3f}</td>
            <td class="{'verdict-s' if ok else 'verdict-f'}">{'Supported' if ok else 'Flagged'}</td></tr>""")
    table = ""
    if rows:
        table = f"""
        <h3>Evidence from the image</h3>
        <table class="scores">
          <tr><th>Finding</th><th>Image match</th><th class="num">Present</th>
              <th class="num">Absent</th><th>Verdict</th></tr>
          {''.join(rows)}
        </table>
        <p class="note">BioViL-T compares the image with "&lt;finding&gt;" and "no &lt;finding&gt;".
        A finding is supported only when the image is closer to the positive statement.</p>"""

    verified = ""
    if n_flag:
        verified = f"""
        <h3>Report with flagged sentences removed</h3>
        <div class="verified">{html.escape(analysis.verified_text) or "(nothing left after removal)"}</div>"""

    note = f'<p class="note">{html.escape(analysis.grounding_note)}</p>' if analysis.grounding_note else ""
    present = {s.status for s in analysis.sentences}
    items = [("supported", "l-s", "Supported by the image"),
             ("flagged", "l-f", "Not supported (possible hallucination)"),
             ("unchecked", "l-u", "Not checked against the image")]
    legend_items = "".join(f'<span class="{c}">{t}</span>' for st, c, t in items if st in present)
    legend = f'<div class="legend">{legend_items}</div>' if legend_items else ""

    return f"""
    <div class="sheet">
      <div class="head">
        <div><h2>Chest radiograph report</h2><div class="sub">Generated by {html.escape(label)}</div></div>
        <div class="right">{datetime.now():%d %b %Y, %H:%M}<br>{seconds:.1f} s</div>
      </div>
      <h3>Findings</h3>
      <div class="body">{body}</div>
      {legend}
      <p class="note"><strong>{summary}.</strong></p>
      {note}
      {table}
      {verified}
    </div>"""


def results_html() -> str:
    rows = rs.load_results()
    if not rows:
        return """
        <div class="sheet"><div class="empty">
          <b>No evaluation results yet.</b><br>
          Run <code>python scripts/evaluate_all_models.py</code>, then
          <code>evaluate_chair.py</code>, and this tab will show the comparison table.
        </div></div>"""
    cols = [c for c in rows[0].keys() if any(r.get(c) not in (None, "") for r in rows)]
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)

    def cell(v):
        if isinstance(v, float):
            return f'<td class="num">{v:.3f}</td>'
        return f"<td>{html.escape(str(v or ''))}</td>"

    body = "".join("<tr>" + "".join(cell(r[c]) for c in cols) + "</tr>" for r in rows)
    return f"""
    <div class="sheet" style="min-height:0">
      <div class="head"><div><h2>Evaluation on the IU X-ray test split</h2>
        <div class="sub">Language metrics against radiologist reports, plus Medical-CHAIR hallucination rates</div></div></div>
      <div style="overflow-x:auto"><table class="scores"><tr>{head}</tr>{body}</table></div>
      <p class="note">Higher is better for the language metrics; lower is better for CHAIR.
      CHAIR-i is the share of reports with at least one finding absent from the
      reference report; CHAIR-s is the share of mentioned findings that are absent.
      Negated findings ("no effusion") are not counted as findings.</p>
    </div>"""


HOW_IT_WORKS = f"""
<div class="sheet" style="min-height:0">
  <div class="head" style="border-bottom:none;margin-bottom:6px"><div><h2>How it works</h2>
    <div class="sub">Vision-language models write fluent reports, and sometimes describe findings that are not there.
    VISION checks each claim against the image before you read it.</div></div></div>
  <div class="flow">
    <div><span class="n">Step 1</span><h4>Write</h4><p>A vision-language model (Moondream2, BLIP-2 or CLIP retrieval) drafts the report.</p></div>
    <div><span class="n">Step 2</span><h4>Extract</h4><p>Each sentence is parsed for clinical findings, skipping negations such as "no pneumothorax".</p></div>
    <div><span class="n">Step 3</span><h4>Ground</h4><p>BioViL-T, a chest X-ray image-text model, scores the image against "finding" and "no finding".</p></div>
    <div><span class="n">Step 4</span><h4>Flag</h4><p>Unsupported sentences are highlighted and removed from the verified version.</p></div>
  </div>
  <div class="prose">
    <h3>Evaluation</h3>
    <p>Models are compared on the IU X-ray test split with BLEU, METEOR, ROUGE-L and CIDEr, a clinical-entity F1,
    and Medical-CHAIR, which measures how often a report mentions findings the radiologist did not.
    A gender and age bias analysis runs on the same outputs.</p>
    <h3>Limits</h3>
    <p>BioViL-T can only verify findings it has seen during training, and a supported finding is not a diagnosis.
    The IU dataset is small (about 3,900 reports), so scores have wide uncertainty.</p>
  </div>
  <p class="disclaimer">Research prototype built for a final-year capstone. Not a medical device and not for clinical use.</p>
</div>"""

# ------------------------------------------------------------------ #
#  Handlers                                                          #
# ------------------------------------------------------------------ #


def on_generate(image, model_key, check_image, progress=gr.Progress()):
    if image is None:
        return empty_sheet()
    import time
    t0 = time.perf_counter()
    progress(0.1, desc=f"Loading {rs.MODELS[model_key][0]} (first run downloads the weights)")
    text, err = rs.generate_report(image, model_key)
    if err:
        return error_sheet(model_key, err)
    progress(0.7, desc="Checking findings against the image")
    analysis = rs.analyse_report(text, image, check_image)
    return report_sheet(model_key, analysis, time.perf_counter() - t0)


def on_ask(image, question, model_key):
    if image is None:
        return "Upload an X-ray first."
    if not (question or "").strip():
        return "Type a question about the image."
    answer, err = rs.answer_question(image, question.strip(), model_key)
    return f"Could not answer: {err}" if err else answer


def on_model_note(model_key):
    return f'<p class="hint">{html.escape(rs.MODELS[model_key][1])}</p>'


# ------------------------------------------------------------------ #
#  Layout                                                            #
# ------------------------------------------------------------------ #

with gr.Blocks(theme=theme, css=CSS, title="VISION | Chest X-ray reports") as demo:
    gr.HTML(masthead_html())

    with gr.Tabs():
        with gr.Tab("Report"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=5, elem_classes="lightbox"):
                    image = gr.Image(type="pil", label="Chest X-ray", height=440,
                                     sources=["upload", "clipboard"])
                    examples = rs.example_images()
                    if examples:
                        gr.Examples(examples=examples, inputs=image, label="Try an IU X-ray test image",
                                    examples_per_page=4)
                    model = gr.Radio(choices=MODEL_CHOICES, value="moondream", label="Model")
                    model_note = gr.HTML(on_model_note("moondream"))
                    check = gr.Checkbox(value=True, label="Check each finding against the image (BioViL-T)")
                    run = gr.Button("Generate report", variant="primary", size="lg")
                with gr.Column(scale=7):
                    sheet = gr.HTML(empty_sheet())

            model.change(on_model_note, model, model_note)
            run.click(on_generate, [image, model, check], sheet)

        with gr.Tab("Ask a question"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=5, elem_classes="lightbox"):
                    q_image = gr.Image(type="pil", label="Chest X-ray", height=400,
                                       sources=["upload", "clipboard"])
                    q_model = gr.Radio(choices=[c for c in MODEL_CHOICES if c[1] != "clip"],
                                       value="moondream", label="Model")
                with gr.Column(scale=7):
                    question = gr.Textbox(label="Question", lines=2,
                                          placeholder="Is there a pleural effusion?")
                    with gr.Row():
                        for q in ("Is the heart enlarged?", "Is there a pneumothorax?",
                                  "Are there any devices or lines?"):
                            gr.Button(q, size="sm").click(lambda q=q: q, None, question)
                    ask = gr.Button("Ask", variant="primary")
                    answer = gr.Textbox(label="Answer", lines=4, interactive=False)
            ask.click(on_ask, [q_image, question, q_model], answer)
            question.submit(on_ask, [q_image, question, q_model], answer)

        with gr.Tab("Results"):
            results = gr.HTML(results_html())

        with gr.Tab("How it works"):
            gr.HTML(HOW_IT_WORKS)

    demo.load(results_html, None, results)  # re-read results/ on every page load


if __name__ == "__main__":
    demo.launch()
