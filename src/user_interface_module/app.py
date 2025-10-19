# Multi-Model VLM UI

import gradio as gr
from PIL import Image
from src.vlm_core_module.model import VLMModel


# Initialize model
model = VLMModel()


def caption(
    image: Image.Image,
    model_choice: str,
    max_new_tokens: int = 150,
    num_beams: int = 5,
    temperature: float = 0.7,
    top_p: float = 0.9,
):
    if image is None:
        return "Please upload an image first."
    # Map display names to model keys
    model_map = {
        "Simple Analyzer": "simple",
        "BLIP-2": "blip2",
        "CLIP": "clip",
        "LLaVA": "llava"
    }
    model_key = model_map.get(model_choice, "simple")
    model.set_model(model_key)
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
    # Map display names to model keys
    model_map = {
        "Simple Analyzer": "simple",
        "BLIP-2": "blip2",
        "CLIP": "clip",
        "LLaVA": "llava"
    }
    model_key = model_map.get(model_choice, "simple")
    model.set_model(model_key)
    return model.answer_question(
        image,
        question,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        temperature=temperature,
        top_p=top_p,
    )


def get_model_info():
    info = model.get_model_info()
    info_text = "## Model Information\n\n"
    
    # Add information for each model
    for model_name, details in info.items():
        display_name = {
            'simple': 'Simple Analyzer',
            'blip2': 'BLIP-2',
            'clip': 'CLIP',
            'llava': 'LLaVA'
        }.get(model_name, model_name)
        
        info_text += f"**{display_name}**\n"
        info_text += f"{details['description']}\n"
        
        if 'features' in details:
            for feature in details['features']:
                info_text += f"- {feature}\n"
        info_text += "\n"
    
    return info_text


with gr.Blocks() as demo:
    gr.Markdown("# 🚀 Multi-Model VLM System")
    gr.Markdown("**BLIP-2** • **CLIP** • **LLaVA** • **Simple Analyzer**")
    
    with gr.Row():
        with gr.Column():
            model_choice = gr.Radio(
                choices=["Simple Analyzer", "BLIP-2", "CLIP", "LLaVA"],
                value="Simple Analyzer",
                label="Select Model",
                info="Choose which model to use for analysis"
            )
            
            with gr.Tab("📝 Caption Generation"):
                img = gr.Image(type="pil", label="Upload Image")
                caption_btn = gr.Button("Generate Caption", variant="primary")
                caption_out = gr.Textbox(label="Generated Caption", lines=3)
                caption_btn.click(
                    fn=caption,
                    inputs=[img, model_choice],
                    outputs=[caption_out],
                )
            
            with gr.Tab("❓ Visual Question Answering"):
                img2 = gr.Image(type="pil", label="Upload Image")
                question = gr.Textbox(label="Ask a Question", placeholder="What do you see in this image?")
                vqa_btn = gr.Button("Get Answer", variant="primary")
                vqa_out = gr.Textbox(label="Answer", lines=3)
                vqa_btn.click(
                    fn=vqa,
                    inputs=[img2, question, model_choice],
                    outputs=[vqa_out],
                )
        
        with gr.Column():
            model_info = gr.Markdown(
                value="""## Model Information
                
**SIMPLE ANALYZER :**
A lightweight, offline model that provides basic image analysis. Best for quick previews and testing.

**BLIP-2 :**
A powerful vision-language model for detailed image understanding and contextual question answering.

**CLIP :**
Contrastive Language-Image Pretraining model for image-text understanding and classification.

**LLaVA :**
A multimodal vision-language model that combines image understanding with conversational reasoning, enabling interactive question answering."""
            )
            
            gr.Markdown("### 🎯 Research Features")
            with gr.Row():
                gr.Markdown("""
                **✅ Bias Evaluation Metrics**  
                **✅ Knowledge Integration**  
                **✅ Hallucination Mitigation**  
                **✅ Multi-Model Support**
                """)


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False, debug=True)
