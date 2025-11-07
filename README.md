# Autonomous AI Video Ad Generator

![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-orange.svg)
![LangGraph](https://img.shields.io/badge/Framework-LangGraph-green.svg)
![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models%20%26%20Diffusers-yellow.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

---

**fully autonomous, multimodal AI system using only open-source models and free-tier infrastructure.**

The system takes a single product concept and orchestrates a series of generative models to produce a complete, ready-to-use promotional video, complete with narration, animated scenes, and background music.

---

## Key Features

* **Fully Autonomous Pipeline**: From a single text input to a final `.mp4` video with zero human intervention.
* **Agentic Orchestration**: Leverages **LangGraph** to create a robust, stateful, and cyclical workflow, enabling tasks like looping through scenes and conditional routing.
* **Multimodal Generation**: Seamlessly integrates multiple AI capabilities:
    * **Text Generation**: LLM (Qwen2-7B) for scriptwriting and storyboarding.
    * **Image Generation**: Text-to-Image (Stable Diffusion XL) for high-quality scene visuals.
    * **Video Generation**: Image-to-Video (Stable Video Diffusion) to animate scenes.
    * **Speech Synthesis**: Text-to-Speech (SpeechT5) with **zero-shot voice cloning** for unique narration.
    * **Music Generation**: Text-to-Music (MusicGen) for a custom background score.
* **Resource & Cost Optimization**: Designed to run on free-tier GPU platforms like Kaggle or Google Colab. It uses 4-bit model quantization and aggressive memory management to fit within VRAM constraints.
* **Multi-GPU Scalability**: Includes an optimized workflow that intelligently distributes model workloads across multiple GPUs (if available) to maximize throughput and reduce generation time.

---

## Architecture & Tech Stack

The core of this project is a stateful graph managed by LangGraph. The graph defines a clear, modular flow, making the system easy to debug, extend, and scale.

### Core Technologies:

* **Orchestration**: `langgraph`
* **LLM & Transformers**: `transformers`, `bitsandbytes` (for 4-bit quantization)
* **Image/Video**: `diffusers`
* **Audio**: `speechbrain`, `torchaudio`, `scipy`
* **Video Assembly**: `moviepy`
* **Core AI Framework**: `torch`

### Agentic Workflow Diagram:

```mermaid
graph TD
    A[Start: Product Concept] --> B{Planner Node (LLM)};
    B --Storyboard & Prompts--> C{Scene Asset Generator Node};
    C --Video & Audio Assets--> D{Router};
    D --More Scenes?--> C;
    D --All Scenes Done--> E{Final Assembler Node};
    E --Music & Stitching--> F[End: Final .mp4 Video];

    subgraph "Scene Generation Loop"
        C
        D
    end
```
---

### Future Directions

This project establishes a strong foundation for a fully autonomous multimodal agent using just opensource models for resource contraint environments. The next logical steps involve increasing the system's **creative autonomy** through self-correction and enhancing its **output quality** with next-generation models.

###### 1. Implement an LLM-as-a-Critic Self-Correction Loop

Instead of a linear pipeline, there could be an adaptive loop where the agent can evaluate and iterate on its own work.

* **Critique Node**: Add a new `vision_critic_node` to the LangGraph workflow, powered by a state-of-the-art Vision-Language Model (VLM) like **`Qwen2.5-VL-Instruct`** or **`Gemma 3`**.
* **Automated Scoring**: After an asset (e.g., an image) is generated, this VLM critic is prompted to evaluate it against the original prompt. It would return a structured JSON response, such as: `{"score": 7, "critique": "Image is good, but lacks the 'cinematic lighting' requested in the prompt."}`.
* **Conditional Routing**: The graph would use this score to make a decision:
    * **If `score > 8`**: The asset is approved, and the graph proceeds to the next step (e.g., video animation).
    * **If `score <= 8`**: The asset is rejected. The graph routes back to a new `prompt_refiner_node`. This node would take the original prompt *and* the critic's feedback to generate a new, improved prompt (e.g., "A dramatic, cinematic shot... *with strong, high-contrast morning light*"). The asset is then regenerated.

* **Advanced: Preference Fine-Tuning (RLAIF)**
    This is the RL-fine-tuned to preference concept. The VLM critic's scores (`score` from 1-10) are used as a reward signal. This signal can then be used to fine-tune the generative models (or the prompt-refining LLM) using an algorithm like **Direct Preference Optimization**. This would autonomously teach the system to get better at generating good assets over time.

###### 2. State-of-the-Art (SOTA) Model Upgrades

With access to more powerful hardware (e.g., H100, A100, or high-VRAM consumer cards), the current models can be swapped for SOTA open-source alternatives to dramatically improve the final video quality.

* **Text-to-Image (From `SDXL`)**
    * **Upgrade to:** **`FLUX.1`** or **`HiDream-I1`** or commercial APIs.
    * **Why:** These models offer significantly better prompt adherence, photorealism, and the ability to render coherent text within images.

* **Image-to-Video (From `Stable Video Diffusion`)**
    * **Upgrade to:** **`Wan2.2-I2V`** or other emerging SOTA models like **`Kling AI` API**
    * **Why:** the current SVD is limited to short (~4 sec) clips with low motion. These newer models can produce longer (10+ sec), higher-resolution videos with much more complex and dynamic motion.

###### 3. Enhancing Narrative & Visual Coherence

* **Character Consistency**: Implement techniques like **IP-Adapters** or **ControlNet** to maintain a consistent character's face or subject's appearance across all generated scenes.
* **Visual Transitions**: Use the final frame of `scene_n-1` as a conditioning image (img2img) for the first frame of `scene_n` to create smoother visual transitions rather than hard cuts.
* **Contextual Storytelling**: In the `planner_node`, instead of generating all prompts at once, generate them one by one, feeding the *previous* scene's description back into the prompt for the *next* scene. Allows the LLM to create more connected and evolving narratives.

