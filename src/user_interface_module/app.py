# Multi-Model VLM UI

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import gradio as gr
from PIL import Image
from src.vlm_core_module.model import VLMModel

# Initialize model
model = VLMModel()

custom_css = """
/* VLM Studio Custom Theme */
:root {
  --primary-red: #e62e2d;
  --bg-color: #ffffff;
  --border-color: #e5e7eb;
  --text-main: #1f2937;
  --text-muted: #6b7280;
}

body, .gradio-container {
    background-color: var(--bg-color) !important;
}

/* Header */
.header-container {
    padding-bottom: 15px;
    margin-bottom: 20px;
    border-bottom: 2px solid var(--border-color);
}
.header-flex {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
}
.app-title {
    font-size: 28px;
    font-weight: 800;
    margin: 0;
    color: var(--text-main);
    display: flex;
    align-items: center;
    gap: 8px;
}
.app-title span {
    color: var(--primary-red);
}
.app-subtitle {
    margin: 0;
    margin-top: 5px;
    color: var(--text-muted);
    font-size: 15px;
}

/* Section titles */
.section-title h3 {
    color: #9ca3af;
    font-size: 13px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin: 0 0 10px 0;
}

/* Model Cards */
.model-row {
    margin-bottom: 30px !important;
    gap: 15px !important;
}
.model-card {
    background-color: white !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 0 !important;
    padding: 15px 15px !important;
    text-align: left !important;
    white-space: pre-wrap !important;
    line-height: 1.4 !important;
    height: 80px !important;
    transition: all 0.2s !important;
    box-shadow: none !important;
    color: var(--text-main) !important;
}
.model-card:hover {
    border-color: #d1d5db !important;
    background-color: #f9fafb !important;
}
.model-card.selected-card {
    border: 2px solid var(--primary-red) !important;
    color: var(--primary-red) !important;
}

/* Tabs */
.custom-tabs {
    border: none !important;
    background: transparent !important;
}
.custom-tabs > div.tab-nav {
    border-bottom: 2px solid var(--border-color) !important;
    gap: 20px !important;
    margin-bottom: 20px !important;
}
.custom-tabs > div.tab-nav > button {
    border: none !important;
    background: transparent !important;
    color: #222 !important;
    font-weight: 600 !important;
    padding: 10px 0 !important;
    font-size: 15px !important;
    opacity: 0.7;
    transition: color 0.2s, opacity 0.2s;
}
.custom-tabs > div.tab-nav > button.selected {
    color: var(--primary-red) !important;
    border-bottom: 3px solid var(--primary-red) !important;
    opacity: 1;
}

/* Disabled button text darker */
.generate-btn:disabled {
    background-color: #f3f4f6 !important;
    color: black;
    border: 1px solid var(--border-color) !important;
}
/* Force all tab text to pure black except selected */
.custom-tabs > div.tab-nav > button {
    border: none !important;
    background: transparent !important;
    color: #000000 !important;
    font-weight: 800 !important;
    padding: 10px 0 !important;
    font-size: 15px !important;
    opacity: 1 !important;
    text-shadow: none !important;
    filter: none !important;
    -webkit-text-fill-color: #000000 !important;
    transition: color 0.2s, opacity 0.2s;
}
.custom-tabs > div.tab-nav > button.selected {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    border-bottom: 3px solid #e62e2d !important;
    opacity: 1 !important;
}

/* Disabled button text pure black and bold */
.generate-btn:disabled {
    background-color: #f3f4f6 !important;
    color: #000 !important;
    font-weight: 800 !important;
    border: 1px solid var(--border-color) !important;
}

/* Override Gradio Image Upload */
.custom-image .upload-container {
    border: 2px dashed #d1d5db !important;
    background-color: transparent !important;
}

/* Generate Button */
.generate-btn {
    margin-top: 20px !important;
    padding: 12px !important;
    border-radius: 4px !important;
    font-weight: 800 !important;
    letter-spacing: 1px !important;
    text-transform: uppercase !important;
    transition: all 0.2s !important;
    box-shadow: none !important;
}
.generate-btn:not(:disabled) {
    background-color: var(--primary-red) !important;
    color: white !important;
    border: none !important;
}
.generate-btn:disabled {
    background-color: #f3f4f6 !important;
    color: #e5e7eb !important;
    border: 1px solid var(--border-color) !important;
}

/* Features */
.feature-badge {
    background: #111;
    color: white;
    font-size: 12px;
    font-weight: bold;
    padding: 8px 12px;
    margin-bottom: 5px;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    width: auto;
}
.feature-badge .bullet {
    width: 6px;
    height: 6px;
    background-color: var(--primary-red);
}
"""

def generate_layout_html():
    return """
    <div class="header-container">
        <div class="header-flex">
            <div>
                <h1 class="app-title">⚡ VLM <span>Studio</span></h1>
                <p class="app-subtitle">Vision language model analysis</p>
            </div>

        </div>
    </div>
    """

def get_right_pane_html(selected_model):
    models = {
        "simple": ("Simple Analyzer", "Lightweight offline model for quick previews and basic analysis."),
        "blip2": ("BLIP-2", "Powerful vision-language model for contextual understanding."),
        "moondream": ("Moondream2", "Fast 1.8B vision-language model optimized for CPU inference."),
    }
    
    html = ""
    for key, (name, desc) in models.items():
        is_active = key == selected_model
        box_style = f"border: {'2px solid #e62e2d' if is_active else '1px solid #e5e7eb'}; padding: 15px; margin-bottom: 15px; background: white;"
        title_color = "#e62e2d" if is_active else "#1f2937"
        bullet_color = "#e62e2d" if is_active else "#e5e7eb"
        
        html += f"""
        <div style="{box_style}">
            <div style="font-weight: bold; font-size: 14px; color: {title_color}; display: flex; align-items: center; gap: 8px; margin-bottom: 8px;">
                <span style="width: 6px; height: 6px; background-color: {bullet_color}; display: inline-block;"></span> {name}
            </div>
            <div style="font-size: 13px; color: #6b7280; line-height: 1.4;">
                {desc}
            </div>
        </div>
        """
    return html

def get_features_html():
    features = [
        "Bias evaluation",
        "Knowledge integration",
        "Hallucination mitigation",
        "Multi-model support"
    ]
    html = ""
    for f in features:
        html += f"""
        <div class="feature-badge">
            <span class="bullet"></span> {f}
        </div><br>
        """
    return html

# Core backend functions
def caption(
    image: Image.Image,
    model_choice: str,
    max_new_tokens: int = 300,
    num_beams: int = 5,
    temperature: float = 0.7,
    top_p: float = 0.9,
):
    if image is None:
        return "Please upload an image first."
    model.set_model(model_choice)
    return model.generate_caption(
        image,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        temperature=temperature,
        top_p=top_p,
    )

def vqa(
    image: Image.Image,
    question: str,
    model_choice: str,
    max_new_tokens: int = 100,
    num_beams: int = 3,
    temperature: float = 0.7,
    top_p: float = 0.9,
):
    if image is None:
        return "Please upload an image first."
    if not question.strip():
        return "Please enter a question."
    model.set_model(model_choice)
    return model.answer_question(
        image,
        question,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        temperature=temperature,
        top_p=top_p,
    )

def medical_report(image: Image.Image):
    """Two-stage BioViL-T → BLIP-2 clinical radiology report."""
    if image is None:
        return "Please upload a chest X-ray image first."
    
    # Check if BioViL-T is available for grounding
    biovil_available = False
    try:
        from src.vlm_core_module.biovil import BioViLWrapper
        biovil = BioViLWrapper()
        biovil_available = biovil.is_available()
        if not biovil_available:
            print("[WARNING] BioViL-T is not available. Medical report will NOT be grounded in clinical findings.")
    except Exception:
        print("[WARNING] BioViL-T is not available (import error). Medical report will NOT be grounded in clinical findings.")
    
    # Generate the report using the current model
    return model.generate_full_report(image)


with gr.Blocks(css=custom_css, title="VLM Studio") as demo:

    # Header
    gr.HTML(generate_layout_html())
    
    # State tracking
    current_model = gr.State("moondream")
    
    # Model Selection Area
    gr.HTML('<div class="section-title"><h3>Select Model</h3></div>')
    
    with gr.Row(elem_classes="model-row"):
        btn_simple = gr.Button("◉  Simple\nQuick offline analysis", elem_id="btn_simple", elem_classes=["model-card"])
        btn_blip2 = gr.Button("⊞  BLIP-2\nContextual understanding", elem_id="btn_blip2", elem_classes=["model-card"])
        btn_moondream = gr.Button("🌙  Moondream2\nFast CPU inference", elem_id="btn_moondream", elem_classes=["model-card", "selected-card"])

    # Main Content Area
    with gr.Row():
        # LEFT COLUMN
        with gr.Column(scale=2):
            with gr.Tabs(elem_classes="custom-tabs"):
                with gr.TabItem("Caption generation"):
                    img_upload_cap = gr.Image(type="pil", label="", elem_classes="custom-image")
                    
                    cap_btn = gr.Button("GENERATE CAPTION", interactive=False, elem_classes="generate-btn")
                    
                    gr.HTML('<div class="section-title" style="margin-top: 20px;"><h3>Generated Caption</h3></div>')
                    cap_out = gr.Textbox(label="", placeholder="Caption will appear here after generation...", lines=4)
                    
                    cap_btn.click(
                        fn=caption,
                        inputs=[img_upload_cap, current_model],
                        outputs=[cap_out]
                    )

                with gr.TabItem("Visual QA"):
                    img_upload_vqa = gr.Image(type="pil", label="", elem_classes="custom-image")
                    question = gr.Textbox(label="", placeholder="What do you see in this image?")
                    
                    vqa_btn = gr.Button("GET ANSWER", interactive=False, elem_classes="generate-btn")
                    
                    gr.HTML('<div class="section-title" style="margin-top: 20px;"><h3>Answer</h3></div>')
                    vqa_out = gr.Textbox(label="", placeholder="Answer will appear here...", lines=3)
                    
                    vqa_btn.click(
                        fn=vqa,
                        inputs=[img_upload_vqa, question, current_model],
                        outputs=[vqa_out],
                    )

                with gr.TabItem("Medical Report"):
                    gr.HTML('<div style="font-size:13px;color:#1f2937;margin-bottom:12px;">Two-stage pipeline: BioViL-T identifies top chest findings → BLIP-2 writes a formal radiology report conditioned on those findings.</div>')
                    img_upload_report = gr.Image(type="pil", label="", elem_classes="custom-image")
                    
                    report_btn = gr.Button("GENERATE MEDICAL REPORT", interactive=False, elem_classes="generate-btn")
                    
                    gr.HTML('<div class="section-title" style="margin-top: 20px;"><h3>Clinical Report</h3></div>')
                    report_out = gr.Textbox(label="", placeholder="Clinical report will appear here...", lines=8)
                    
                    report_btn.click(
                        fn=medical_report,
                        inputs=[img_upload_report],
                        outputs=[report_out],
                    )


        # RIGHT COLUMN
        with gr.Column(scale=1):
            gr.HTML('<div class="section-title"><h3>Model Info</h3></div>')
            info_pane = gr.HTML(get_right_pane_html("moondream"))
            
            gr.HTML('<div class="section-title" style="margin-top: 20px;"><h3>Research Features</h3></div>')
            gr.HTML(get_features_html())


    # State management functions for card clicks
    def select_simple():
        return "simple", gr.update(elem_classes=["model-card", "selected-card"]), gr.update(elem_classes=["model-card"]), gr.update(elem_classes=["model-card"]), get_right_pane_html("simple")

    def select_blip2():
        return "blip2", gr.update(elem_classes=["model-card"]), gr.update(elem_classes=["model-card", "selected-card"]), gr.update(elem_classes=["model-card"]), get_right_pane_html("blip2")

    def select_moondream():
        return "moondream", gr.update(elem_classes=["model-card"]), gr.update(elem_classes=["model-card", "selected-card"]), gr.update(elem_classes=["model-card"]), get_right_pane_html("moondream")

    # Wire up the model cards
    btn_simple.click(fn=select_simple, outputs=[current_model, btn_simple, btn_blip2, btn_moondream, info_pane])
    btn_blip2.click(fn=select_blip2, outputs=[current_model, btn_simple, btn_blip2, btn_moondream, info_pane])
    btn_moondream.click(fn=select_moondream, outputs=[current_model, btn_simple, btn_blip2, btn_moondream, info_pane])

    # Enable "Generate" button only if image is uploaded
    def check_image(img):
        return gr.update(interactive=(img is not None))
        
    img_upload_cap.change(fn=check_image, inputs=[img_upload_cap], outputs=[cap_btn])
    img_upload_vqa.change(fn=check_image, inputs=[img_upload_vqa], outputs=[vqa_btn])
    img_upload_report.change(fn=check_image, inputs=[img_upload_report], outputs=[report_btn])

    # Fix tab text color via demo.load JS (only working method in Gradio)
    demo.load(
        fn=None,
        js="""
        () => {
            const style = document.createElement('style');
            style.textContent = `
                button[role="tab"] {
                    color: #000000 !important;
                    opacity: 1 !important;
                    -webkit-text-fill-color: #000000 !important;
                }
                button[role="tab"].selected {
                    color: #000000 !important;
                    -webkit-text-fill-color: #000000 !important;
                    border-bottom: 3px solid #e62e2d !important;
                }
            `;
            document.head.appendChild(style);
        }
        """
    )

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Medical VQA Web Interface")
    parser.add_argument("--port", type=int, default=7865, help="Server port (default: 7865)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Server host (default: 127.0.0.1)")
    args = parser.parse_args()
    
    # Try the specified port, then subsequent ports if unavailable
    port = args.port
    max_attempts = 10
    for attempt in range(max_attempts):
        try:
            print(f"Attempting to start server on {args.host}:{port}...")
            demo.launch(server_name=args.host, server_port=port, share=False, debug=True)
            break
        except OSError as e:
            if "Cannot find empty port" in str(e):
                port += 1
                print(f"Port {port - 1} is in use, trying port {port}...")
                continue
            raise
    else:
        print(f"Could not find an available port in range {args.port}-{port}")
        raise OSError(f"Cannot find empty port in range: {args.port}-{port}")
